"""I leave with my answer in flight, come back, my return fails to start, and I keep my answer.

C2 carrier 2b (S7i, R27). Page P1 holds conversation S on peer A and says U; the
server accepts U durably. P1 hides, so A departs owing U (T8), and P1 comes back,
so the page offers S again: B, beside A's departure (§4 rule 2). The
`fail_promotion` seam, keyed by P1's own page id (`client_id`, read from its offer
URL), fails every promotion from P1 while armed. A's departure is still U's owner
and must answer it: nothing cancels it at B's grant (C2 §5.6, "a fresh peer's
return moves no work until S11's hand-off at commit").

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Precondition (H7).** Both workers quiescent before anything starts, or VOID.
U is in flight when the return fails: S has stored no answer when the first
`fired` is read, or VOID.

**Observation window (G-17).** From the `server.log` byte offset before P1's press
to the cutoff before cleanup. The seam outlives the decode, reply and commit guard,
and is always disarmed before anything is asserted,
so a red run reads RED, never `released_by_timeout` (VOID): a seam that lets go at
its deadline voids only up to where the disarm is sent (`observed_to`); one that
expires while an unanswered disarm is waited out is kept in the witness.
- `returning_replacement_failed`: a `test_seam fail_promotion outcome=fired` for a
  peer of S other than A, in A's worker. The window held the return under test.
  Reddens with none.
- `answer_stored_within_the_wait`: S stored U's answer within the derived guard.
  Reddens if not (mutation).
- `one_reply_attempt_in_a`: the `llm.attempt_started operation=reply turn_id=U`
  records name exactly `[A]`. Reddens on none, two, or another peer.

**RED (G-14, R27).** What this was written to catch (B's connect cancelled A's work,
spec rt:1984-1991 → 1618-1632) went in S7e-S7f, so it is green at HEAD. Mutation:
the grant-time cancel restored — B's build fences off and cancels the same session's
departure (`65a2b1f`'s removed branch) → A's causal cancellation assertion RED.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.carrier_guards import failed_return_evidence
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    await_quiescence,
    drive_seam,
    observe_stored_answers,
    peer_id,
    say_one_turn,
    seams_let_go_at_their_deadline,
    stored_answers,
    void_carrier,
    wait_until_accepted,
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.deadline import declared_wait
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.server_events import JsonRecord, ServerEventCursor
from therapy.voice.lifecycle_seams import FAIL_PROMOTION_CONTROL_ROOM_S
from therapy.voice.recovery_policy import failed_return_observation_s

if TYPE_CHECKING:
    from playwright.sync_api import CDPSession

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: Recording plus reply and commit; this is a hang guard, not a delivery SLA.
_ANSWER_WAIT_S: Final = failed_return_observation_s()
_SEAM_DEADLINE_S: Final = _ANSWER_WAIT_S + FAIL_PROMOTION_CONTROL_ROOM_S
_AC: Final = "C2-carrier-2b"

# One marker per gated assert, printed ahead of it.
_gate = partial(
    print_gate_assertion,
    _AC,
    "a-returning-replacement-that-fails-does-not-lose-my-answer",
    start="server.log offset just before P1's press of U",
    end="server.log cutoff before the seam is disarmed",
)


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _host_of(log: Path, pc_id: str) -> object:
    """The process that promoted `pc_id`, by its own `voice.peer_promotion`."""
    promoted = _named(
        records(log),
        **{
            "event.name": "voice.peer_promotion",
            "operation": "promoted",
            "pc_id": pc_id,
        },
    )
    assert len(promoted) == 1, f"peer {pc_id!r} was promoted {len(promoted)} times"
    return promoted[0].get("service.instance.id")


def _a_return_failed(session_id: str, peer_a: str) -> Callable[[JsonRecord], bool]:
    def failed(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "test_seam"
            and record.get("operation") == "fail_promotion"
            and record.get("outcome") == "fired"
            and record.get("session_id") == session_id
            and record.get("pc_id") != peer_a
        )

    return failed


def test_a_returning_replacement_that_fails_does_not_lose_my_answer(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)

    page = lifecycle_fault_pages()
    offers = OfferLog.watch(page)
    open_empty_conversation(page, server)
    session = current_session_id(page)
    peer_a = peer_id(page)
    client_id = offers.client_id()
    host_a = _host_of(log, peer_a)

    start_offset = log.stat().st_size
    turn = say_one_turn(page)
    wait_until_accepted(page, turn)
    armed_from = log.stat().st_size

    fired: JsonRecord | None = None
    answers_when_it_failed: int | None = None
    answered = False
    answered_after_s: float | None = None
    polls_timed_out = 0
    mechanism = "never hidden"
    visibility: CDPSession | None = None
    with ServerEventCursor(log) as cursor:
        armed = drive_seam(
            server,
            "fail_promotion",
            "arm",
            client_id=client_id,
            deadline_s=_SEAM_DEADLINE_S,
        )
        try:
            visibility, mechanism = hide_page(page)
            hidden_at = time.monotonic()
            show_page(page, visibility)
            visibility = None
            deadline = hidden_at + _ANSWER_WAIT_S
            try:
                with declared_wait(_ANSWER_WAIT_S + BROWSER_COMMAND_TIMEOUT_S, "the failed return's record"):
                    fired = cursor.wait_for(
                        _a_return_failed(session, peer_a),
                        timeout=max(deadline - time.monotonic(), 0.001),
                    ).record
                answers_when_it_failed = stored_answers(server, session)
            except TimeoutError:
                fired = None
            def ownership_lost() -> bool:
                causal = failed_return_evidence(
                    records(log, armed_from), peer=peer_a, session=session, turn=turn
                )
                return bool(causal.cancelled or causal.claim_drops or causal.wedges)

            answer = observe_stored_answers(
                server, session, 1, deadline=deadline, stop=ownership_lost,
            )
            polls_timed_out = answer.timeouts
            answered = answer.answered_at is not None
            if answer.answered_at is not None:
                answered_after_s = round(answer.answered_at - hidden_at, 1)
        finally:
            if visibility is not None:
                show_page(page, visibility)
            # Observation ends here: what the log gains while the seam is disarmed
            # is not what was judged.
            observed_to = log.stat().st_size
            disarmed = cleanup.release("fail_promotion", client_id=client_id)
    end_offset = log.stat().st_size

    window = records(log, start_offset, observed_to)
    causal = failed_return_evidence(
        records(log, armed_from, observed_to), peer=peer_a, session=session, turn=turn
    )
    if causal.wedges:
        void_carrier("inference replacement interrupted the failed-return stimulus",
                     {"wedged": causal.wedges}, pending={}, explains={})
    timeouts, expired_in_cleanup = seams_let_go_at_their_deadline(
        log, start_offset, observed_to
    )
    if timeouts:
        void_carrier(
            "a seam let go at its deadline",
            {"released": timeouts},
            pending={},
            explains={},
        )
    fires = [record for record in window if _a_return_failed(session, peer_a)(record)]
    attempts = _named(
        window,
        **{"event.name": "llm.attempt_started", "operation": "reply", "turn_id": turn},
    )
    measured: dict[str, object] = {
        "fired": [(r.get("pc_id"), r.get("service.instance.id")) for r in fires],
        "answers_when_the_return_failed": answers_when_it_failed,
        "answered": answered,
        "answered_after_hide_s": answered_after_s,
        "session_reads_timed_out": polls_timed_out,
        "a_detached": causal.started,
        "a_cancelled": causal.cancelled,
        "u_claim_drops": causal.claim_drops,
        "reply_attempt_peers": [r.get("pc_id") for r in attempts],
        "reply_attempt_hosts": [r.get("service.instance.id") for r in attempts],
        "offer_statuses": offers.statuses,
        "offers": len(offers.urls),
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "turn_id": turn,
        "peer_a": peer_a,
        "host_a": host_a,
        "client_id": client_id,
        "first_fired": fired,
        "visibility": mechanism,
        "arm": armed,
        "disarm": disarmed,
        "window_bytes": [start_offset, observed_to, end_offset],
        # Expired while an unanswered disarm was waited out: nothing judged changed.
        "seams_expired_in_cleanup": expired_in_cleanup,
    }
    print("[carrier2b] " + json.dumps(measured | witness, default=str), flush=True)

    returned_and_failed = bool(fires) and all(
        r.get("service.instance.id") == host_a for r in fires
    )
    _gate(
        {"returning_replacement_failed": returned_and_failed},
        measured=measured,
        witness=witness,
    )
    assert returned_and_failed, (
        "no return of P1 to S failed to start beside A's departure within the wait, "
        f"so the window never held what this carrier asks about: {measured!r}"
    )
    _gate(
        {"a_detached_and_not_cancelled": bool(causal.started) and not causal.cancelled,
         "u_claim_not_dropped": not causal.claim_drops},
        measured=measured, witness=witness,
    )
    assert causal.started, "A never detached while the failed return was armed"
    assert not causal.cancelled, f"A's detached answer was cancelled: {causal.cancelled}"
    assert not causal.claim_drops, f"A dropped U's claim during the armed return: {causal.claim_drops}"
    assert not polls_timed_out, f"session reads timed out during the failed return: {measured}"
    if answers_when_it_failed:
        void_carrier(
            "U was already answered when the return failed, so nothing was in flight",
            measured,
            pending={"answer_stored_within_the_wait": answered},
            explains={},
        )
    _gate(
        {"answer_stored_within_the_wait": answered},
        measured=measured,
        witness=witness,
    )
    assert answered, (
        f"U's answer was not stored within {_ANSWER_WAIT_S:g} s of the hide while "
        f"every return of P1 failed to start: {measured!r}"
    )
    in_a = [r.get("pc_id") for r in attempts] == [peer_a]
    _gate({"one_reply_attempt_in_a": in_a}, measured=measured, witness=witness)
    assert in_a, f"U was not answered by A's one reply attempt: {measured!r}"
    cleanup.judge()
