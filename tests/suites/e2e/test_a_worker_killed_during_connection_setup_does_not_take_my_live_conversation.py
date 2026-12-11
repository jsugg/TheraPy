"""A worker dies while one of my connections is being set up; I lose nothing to it.

C3 Part 1 (R33; C2 T1-T5b, T14). Page P1 holds conversation A, live. A second
connection is set up, and the worker it is set up in is killed (SIGKILL through the
container) at one boundary of that setup, acknowledged by the barrier holding it
there (its `test_seam held` record names the process, by incarnation and pid). Six
boundaries, one per case:

- `before_answer`: P2's new conversation, in the other worker, before its answer
  leaves (`hold_before_answer`);
- `after_route`: the same, once main has routed it and it connects
  (`hold_before_peer_connected`);
- `before_commit`: the same, granted and built, before its commit (`barrier`);
- `after_worker_commit`: the same, committed in its worker, before main hears of it
  (`hold_before_committed`);
- `after_main_commit`: the same, once main applied its commit (main's
  `voice.peer_promotion operation=commit_round_trip`); A is then retired by design;
- `same_worker_before_commit`: P2 opens A's own conversation, which places it beside
  A (§4 rule 2), and the worker under both is killed before P2's commit.

A candidate in another process is uncommitted until main commits it (I4, I7), so A
survives its death untouched. A candidate beside A dies with A: that death promises
my conversation's recovery, not its peer's survival. Either way the dead
incarnation's routes and reservations go (T14), and the next offer lands on a living
one.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). P2 offered nothing before
its seam was armed. The barrier was reached (its `held` record), in the worker the
case places P2 in, and the seam was never `released_by_timeout`, nor let go by the dying process before its kill; main's commit was
witnessed for `after_main_commit`.

**Observation windows (G-17).**
- *The kill*: from the cursor opened before P2 offers to `/ready` listing the dead
  index's successor (<= 120 s after the kill).
  - `pending_offer_explicit`: P2's offer was answered 200 before the kill, or, held
    before its answer, refused 503 by the kill. Reddens on no answer or another code.
  - `dead_reservations_gone`: the successor's lane free, with no attempt and no
    departure. Reddens on a lane still held, or an attempt left counted.
  - `a_not_retired` (A in another process): no `voice.retirement pc_id=A` up to the
    end of the window, and A's worker's lane still held. Reddens on either.
- *My next utterance* (A in another process): from P1's press to A's stored answer
  (inside its derived guard). `a_answers_in_a`: one stored answer, reply attempts `[A]`.
- *My recovery* (`same_worker_before_commit`): from the kill to P1's new peer
  promoted outside the dead process (<= 90 s). `my_conversation_recovered`: P1 is
  listening in A's conversation; `nothing_of_mine_lost`: its stored answer is there.
- *The next offer*: from P2's `#session-new` click to its peer promoted (<= 90 s).
  `next_offer_on_a_living_incarnation`: promoted by a process other than the dead one.

**RED (G-14).** Inherited from C2: each boundary already holds at HEAD. Mutations:
`DispatchState.built` retires the committed slot at T5a instead of T5b ->
`a_not_retired` RED for `before_commit` and `after_worker_commit`; `worker_dead`
keeps the dead incarnation's slots -> `dead_reservations_gone` RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    PageSilence,
    ReadyBody,
    SeamName,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    page_client_id,
    peer_id,
    promoted_outside,
    read_ready,
    say_one_turn,
    seams_let_go_at_their_deadline,
    stored_answers,
    void_carrier,
    wait_for_held,
    wait_for_ready,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_a_connected_replacement_that_fails_to_start_leaves_my_conversation_live import (
    _open_the_same_conversation,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    CONNECT_CEILING_MS,
    current_session_id,
    open_empty_conversation,
    process_identities,
)
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.server_events import JsonRecord, ServerEventCursor

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: P2 loads the app, offers, connects, is granted and builds, on a shared box.
_REACHED_WITHIN_S: Final = 60.0
#: Under the barriers' own 30 s ceiling: they hold until the kill.
_SEAM_DEADLINE_S: Final = 30.0
#: One real worker warm-up beside a conversation (harness-impact: ~18 s quiet).
_REPLACED_WITHIN_S: Final = 120.0
#: A real decode and the capped model's answer, on a shared box.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: Chrome's consent failure, the client's quiet grace and its reconnect budget.
_RECOVERS_WITHIN_S: Final = 90.0
_AC: Final = "C3-part1"
_CLAIM: Final = "a-worker-killed-during-connection-setup-takes-nothing-of-mine"


@dataclass(frozen=True, slots=True)
class _Boundary:
    """Where the second connection is when its worker dies, and what that leaves."""

    #: The barrier holding it there; None when main's commit is the boundary.
    seam: SeamName | None
    #: P2 opens A's own conversation, so it is set up in A's worker.
    beside_a: bool
    #: P2's offer had its answer before the kill.
    answered: bool

    @property
    def a_survives(self) -> bool:
        """A, in another process, is untouched until a candidate commits (I7)."""
        return not self.beside_a and self.seam is not None


_BOUNDARIES: Final[dict[str, _Boundary]] = {
    "before_answer": _Boundary("hold_before_answer", beside_a=False, answered=False),
    "after_route": _Boundary(
        "hold_before_peer_connected", beside_a=False, answered=True
    ),
    "before_commit": _Boundary("barrier", beside_a=False, answered=True),
    "after_worker_commit": _Boundary(
        "hold_before_committed", beside_a=False, answered=True
    ),
    "after_main_commit": _Boundary(None, beside_a=False, answered=True),
    "same_worker_before_commit": _Boundary("barrier", beside_a=True, answered=True),
}


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _host_of(log: Path, pc_id: str) -> str:
    """The process that promoted `pc_id`, by its own `voice.peer_promotion`."""
    (promoted,) = _named(
        records(log),
        **{
            "event.name": "voice.peer_promotion",
            "operation": "promoted",
            "pc_id": pc_id,
        },
    )
    return cast(str, promoted["service.instance.id"])


def _load_without_connecting(page: Page, server: str) -> None:
    """A second device of the same owner, on the app's front page, not connected."""
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    expect(page.locator("#session-new")).to_be_visible()


def _promoted_by(cursor: ServerEventCursor, pc_id: str) -> str | None:
    """The process that promoted `pc_id`: after main's commit, from its own record."""
    try:
        promoted = cursor.wait_for_fields(
            {
                "event.name": "voice.peer_promotion",
                "operation": "promoted",
                "pc_id": pc_id,
            },
            timeout=_REACHED_WITHIN_S,
        ).record
    except TimeoutError:
        return None
    return cast("str | None", promoted.get("service.instance.id"))


def _host_entry(body: ReadyBody, index: object) -> dict[str, object] | None:
    hosts = body.get("hosts")
    if not isinstance(hosts, list):
        return None
    for entry in cast("list[object]", hosts):
        if isinstance(entry, dict):
            fields = cast("dict[str, object]", entry)
            if fields.get("index") == index:
                return fields
    return None


def _successor_attached(index: object) -> Callable[[ReadyBody], bool]:
    """`/ready` lists the dead index again: its successor attached, whatever it holds."""
    return lambda body: _host_entry(body, index) is not None


def _boundary_reached(
    cursor: ServerEventCursor, log: Path, since: int, boundary: _Boundary, peer_a: str
) -> JsonRecord | None:
    """The record that acknowledges the boundary: a barrier's `held`, else main's
    `commit_round_trip` for P2's peer."""
    if boundary.seam is not None:
        return wait_for_held(log, since, boundary.seam, within_s=_REACHED_WITHIN_S)
    main = process_identities(log).main
    try:
        return cursor.wait_for(
            lambda record: (
                record.get("event.name") == "voice.peer_promotion"
                and record.get("operation") == "commit_round_trip"
                and record.get("service.instance.id") == main
                and record.get("pc_id") not in (None, peer_a)
            ),
            timeout=_REACHED_WITHIN_S,
        ).record
    except TimeoutError:
        return None


@pytest.mark.parametrize("case", list(_BOUNDARIES))
def test_a_worker_killed_during_connection_setup_does_not_take_my_live_conversation(
    case: str,
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    boundary = _BOUNDARIES[case]
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)
    gate = partial(print_gate_assertion, _AC, f"{_CLAIM}:{case}")

    first = lifecycle_fault_pages()
    first_silence = PageSilence.install(first)
    open_empty_conversation(first, server)
    session = current_session_id(first)
    peer_a = peer_id(first)
    if boundary.beside_a:
        # P2 opens A's conversation from the store (`#session/<id>`): it must be there.
        opening = say_one_turn(first)
        wait_until_accepted(first, opening)
        assert wait_for_stored_answers(
            server, session, 1, within_s=_ANSWERED_WITHIN_S
        ), f"A's conversation {session!r} never stored its first answer"
    host_a = _host_of(log, peer_a)

    second = lifecycle_fault_pages()
    offers = OfferLog.watch(second)
    second_silence = PageSilence.install(second)
    _load_without_connecting(second, server)
    second_page = page_client_id(second)
    if offers.urls:
        void_carrier(
            "the second device offered before its seam was armed",
            {"offers": offers.urls},
            pending={},
            explains={},
        )
    witness: dict[str, object] = {
        "server": server,
        "session_a": session,
        "peer_a": peer_a,
        "host_a": host_a,
        "second_page": second_page,
    }
    start_offset = log.stat().st_size
    with ServerEventCursor(log) as cursor:
        if boundary.seam is not None:
            drive_seam(
                server,
                boundary.seam,
                "arm",
                client_id=second_page,
                deadline_s=_SEAM_DEADLINE_S,
            )
        if not boundary.a_survives and not boundary.beside_a:
            # A is retired by P2's commit, by design; its page must not take it back.
            first_silence.silence(True)
        try:
            if boundary.beside_a:
                _open_the_same_conversation(second, server, session)
            else:
                second.locator("#session-new").click()
            reached = _boundary_reached(cursor, log, start_offset, boundary, peer_a)
            if reached is None:
                void_carrier(
                    f"{case}: the boundary was never reached",
                    {"offers": offers.urls, "statuses": offers.statuses},
                    pending={},
                    explains={},
                )
            peer_b = cast("str | None", reached.get("pc_id"))
            victim_instance = (
                cast(str, reached["service.instance.id"])
                if boundary.seam is not None
                else _promoted_by(cursor, cast(str, peer_b))
            )
            if victim_instance is None:
                void_carrier(
                    f"{case}: P2's peer was committed and never promoted",
                    {"reached": reached},
                    pending={},
                    explains={},
                )
            victim = _warm_record(log, victim_instance)
            witness.update(
                reached=reached,
                peer_b=peer_b,
                victim={k: victim.get(k) for k in ("index", "incarnation", "pid")},
            )
            beside = victim_instance == host_a
            acknowledged = boundary.seam is None or (
                reached.get("pid") == victim.get("pid")
                and reached.get("incarnation") == victim.get("incarnation")
            )
            if beside != boundary.beside_a or not acknowledged:
                void_carrier(
                    f"{case}: the boundary was reached in the wrong process",
                    {"beside_a": beside, "acknowledged": acknowledged} | witness,
                    pending={},
                    explains={},
                )
            # Its recovery would offer again and race what is judged here.
            second_silence.silence(True)
            _kill(cast(int, victim["pid"]))
            try:
                successor = cursor.wait_for(
                    lambda record: (
                        record.get("event.name") == "worker.warm"
                        and record.get("index") == victim.get("index")
                        and record.get("incarnation") != victim.get("incarnation")
                        and record.get("outcome") == "success"
                    ),
                    timeout=_REPLACED_WITHIN_S,
                ).record
            except TimeoutError:
                successor = None
        finally:
            # The seam's part ends here, its hold dead with the worker: an expiry
            # while this release is waited out is not what was judged.
            observed_to = log.stat().st_size
            if boundary.seam is not None:
                cleanup.release(boundary.seam, client_id=second_page)
        replaced = (
            None
            if successor is None
            else wait_for_ready(
                server,
                _successor_attached(victim.get("index")),
                what=f"worker {victim.get('index')}'s successor attached",
                within_s=_REPLACED_WITHIN_S,
            )
        )
        end_offset = log.stat().st_size
        window = records(log, start_offset, end_offset)
        timeouts, expired_in_cleanup = seams_let_go_at_their_deadline(
            log, start_offset, observed_to
        )
        witness["seams_expired_in_cleanup"] = expired_in_cleanup
        if timeouts:
            void_carrier(
                f"{case}: a seam let go at its deadline",
                {"released": timeouts, "window": window[-40:]},
                pending={},
                explains={},
            )
        if boundary.seam is not None and let_go_before_its_death(window, reached):
            void_carrier(
                f"{case}: the barrier let go before the kill, past its boundary",
                {"let_go": let_go_before_its_death(window, reached)},
                pending={},
                explains={},
            )
        successor_lane = (
            None if replaced is None else _host_entry(replaced, victim.get("index"))
        )
        a_lane = (
            None
            if replaced is None or boundary.beside_a
            else _host_entry(replaced, _warm_record(log, host_a).get("index"))
        )
        retirements_of_a = _named(
            window, **{"event.name": "voice.retirement", "pc_id": peer_a}
        )
        # Read from the pages first: Playwright hands over the responses it holds for
        # P2's offers only inside a call into it.
        refused = {"first": first_silence.refused, "second": second_silence.refused}
        measured: dict[str, object] = {
            "offer_statuses": list(offers.statuses),
            "successor": None if successor is None else successor.get("incarnation"),
            "successor_lane": successor_lane,
            "a_lane": a_lane,
            "retirements_of_a": [
                (r.get("cause"), r.get("outcome")) for r in retirements_of_a
            ],
            "refused": refused,
        }
        print(f"[c3-part1:{case}] " + json.dumps(measured | witness, default=str))
        kill_gate = partial(
            gate,
            start="cursor opened before P2's offer",
            end="/ready lists the dead index's successor (<= 120 s after the kill)",
            measured=measured,
            witness=witness,
        )
        statuses = cast("list[int]", measured["offer_statuses"])
        first_status = statuses[0] if statuses else None
        explicit = first_status == (200 if boundary.answered else 503)
        kill_gate({"pending_offer_explicit": explicit})
        assert explicit, (
            f"P2's offer neither succeeded nor failed explicitly: {measured!r}"
        )
        gone = successor_lane is not None and (
            successor_lane.get("lane"),
            successor_lane.get("attempts"),
            successor_lane.get("departures"),
        ) == ("free", 0, 0)
        kill_gate({"dead_reservations_gone": gone})
        assert gone, f"the dead incarnation's slots outlived it: {measured!r}"
        if boundary.a_survives:
            untouched = not retirements_of_a and (
                a_lane is not None and a_lane.get("lane") == "held"
            )
            kill_gate({"a_not_retired": untouched})
            assert untouched, (
                f"a candidate that never committed took A with it: {measured!r}"
            )

        if boundary.a_survives:
            expect(first.locator("#status")).to_have_text(
                "listening", timeout=CONNECT_CEILING_MS
            )
            next_offset = log.stat().st_size
            following = say_one_turn(first)
            wait_until_accepted(first, following)
            answered = wait_for_stored_answers(
                server, session, 1, within_s=_ANSWERED_WITHIN_S
            )
            attempts = _named(
                records(log, next_offset),
                **{
                    "event.name": "llm.attempt_started",
                    "operation": "reply",
                    "turn_id": following,
                },
            )
            peers = [r.get("pc_id") for r in attempts]
            in_a = answered and peers == [peer_a]
            gate(
                {"a_answers_in_a": in_a},
                start="P1's press after the kill",
                end=f"A's stored answer (<= {_ANSWERED_WITHIN_S:g} s)",
                measured={"answered": answered, "reply_attempt_peers": peers},
                witness=witness,
            )
            assert in_a, f"A did not answer my next utterance itself: {peers!r}"

        recovered: JsonRecord | None = None
        if boundary.beside_a:
            try:
                recovered = cursor.wait_for(
                    promoted_outside(victim_instance, peer_a, peer_b),
                    timeout=_RECOVERS_WITHIN_S,
                ).record
            except TimeoutError:
                recovered = None
            back = recovered is not None
            if back:
                expect(first.locator("#status")).to_have_text(
                    "listening", timeout=CONNECT_CEILING_MS
                )
            kept = back and current_session_id(first) == session
            answers = stored_answers(server, session)
            gate(
                {
                    "my_conversation_recovered": kept,
                    "nothing_of_mine_lost": answers == 1,
                },
                start="the SIGKILL of the worker under A and P2",
                end="P1's new peer promoted outside it (<= 90 s)",
                measured={"recovered": recovered, "answers": answers},
                witness=witness,
            )
            assert kept, (
                f"my conversation did not recover from its worker's death: {recovered!r}"
            )
            assert answers == 1, f"my conversation lost its stored answer: {answers}"

        second_silence.silence(False)
        second.locator("#session-new").click()
        earlier = (victim_instance, peer_a, peer_b)
        if recovered is not None:
            earlier = (*earlier, recovered.get("pc_id"))
        try:
            landed = cursor.wait_for(
                promoted_outside(*earlier), timeout=_RECOVERS_WITHIN_S
            ).record
        except TimeoutError:
            landed = None
        living = process_identities(log).workers - {victim_instance}
        on_living = landed is not None and landed.get("service.instance.id") in living
        gate(
            {"next_offer_on_a_living_incarnation": on_living},
            start="P2's #session-new click after the kill",
            end="its peer promoted (<= 90 s)",
            measured={"landed": landed, "ready": read_ready(server)},
            witness=witness,
        )
        assert on_living, f"the next offer did not reach a living worker: {landed!r}"
    cleanup.judge()
