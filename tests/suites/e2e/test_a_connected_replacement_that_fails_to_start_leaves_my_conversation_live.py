"""A second device joins my conversation, fails to start, and my conversation stays live.

C2 carrier 2 (S7i, R27). Page P1 holds conversation S on peer A. Page P2, a second
device of the same owner, opens S: its offer lands beside A (§4 rule 2), connects,
and is granted promotion (T4). The `fail_promotion` seam, keyed by session S (H6,
no client change), fails that build, as a replacement that dies would (T6). A is
the session's committed slot and must be untouched until a replacement COMMITS
(I7): it is not retired, and it answers P1's next utterance itself.

P2's lifecycle seam is reached through the shipped UI: `#session/<S>` (the
notification path) opens S, the screen-reader connect control connects it.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Precondition (H7).** Both workers quiescent before anything starts, or VOID.
S is stored before P2 opens it — P1 speaks once and is answered — because a page
opens a conversation through the store (`#session/<id>`, the notification path).

**Observation windows (G-17).**
- *Replacement*: from the `server.log` byte offset just before the seam is armed to
  the offset just after it is released, which follows P2's `test_seam
  fail_promotion outcome=fired`. The spec closes P2 there so its recovery cannot
  preempt A (js:5995-5999); here P2 is silenced instead (`silence_page`) and left
  open until teardown, because at this step a page's close announces owner-left
  with no page id, which main applies to the account's committed conversation —
  A — whichever page sent it (`WorkerDispatcher._owner_left`, LD2 until S9).
  Its refused offers and hang-ups are recorded.
  - `replacement_failed_beside_a`: at least one `fired`, every one for a peer other
    than A, in A's worker. The liveness witness for the next assert: the capture
    saw A's worker in this very window. Reddens with no `fired`.
  - `a_not_retired`: no `voice.retirement pc_id=A`. Reddens on one (mutation).
- *Next utterance*: from the offset before P1's second press to the offset once S
  stores its second answer (≤ 240 s).
  - `next_utterance_answered`: the second answer is stored. Reddens if not.
  - `next_utterance_answered_in_a`: its `llm.attempt_started operation=reply` records
    name exactly `[A]`. Reddens on another peer or a second attempt.

VOID: `test_seam outcome=released_by_timeout` inside the replacement window.

**RED (G-14, R27).** What this was written to catch (A retired before B's build could
fail, spec rt:1821) went in S7e-S7f, so it is green at HEAD. Mutation: retire the
committed slot at the grant (T4, `DispatchState.peer_connected`) → `a_not_retired`
RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    await_quiescence,
    drive_seam,
    peer_id,
    say_one_turn,
    seams_let_go_at_their_deadline,
    silence_page,
    void_carrier,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.voice_helpers import (
    CONNECT_CEILING_MS,
    current_session_id,
    open_empty_conversation,
    wait_for,
)
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.server_events import ServerEventCursor
from tests.utils.type_contracts import PointerDispatcher

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: A real decode, the capped model's answer and its voice, on a shared box.
_ANSWERED_WITHIN_S: Final = 240.0
#: P2 loads the app, reads S, offers, connects and is granted a build.
_FIRED_WITHIN_S: Final = 60.0
_AC: Final = "C2-carrier-2"
_CLAIM: Final = "a-connected-replacement-that-fails-to-start-leaves-a-live"
# One marker per gated assert, printed ahead of it, per window.
_replacement_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="server.log offset just before fail_promotion is armed for S",
    end="server.log offset just after the seam is released, after fired; P2 silenced",
)
_next_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="server.log offset just before P1's second press",
    end="S stores its second answer (<= 240 s)",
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


def _open_the_same_conversation(page: Page, server: str, session_id: str) -> None:
    """Open S on a second device the way a tapped notification does, then connect."""
    page.goto(f"{server}/#session/{session_id}")
    wait_for(
        page,
        """(sessionId) => (0, eval)(
          "typeof openSessionId === 'string' ? openSessionId : null"
        ) === sessionId""",
        session_id,
        f"the second device never opened conversation {session_id!r}",
        timeout_ms=CONNECT_CEILING_MS,
    )
    # The shipped connect control is screen-reader only, so it is dispatched to.
    cast("PointerDispatcher", page.locator("#connect")).dispatch_event("click", {})


def test_a_connected_replacement_that_fails_to_start_leaves_my_conversation_live(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)

    first: Page = lifecycle_fault_pages()
    open_empty_conversation(first, server)
    session = current_session_id(first)
    peer_a = peer_id(first)
    opening = say_one_turn(first)
    wait_until_accepted(first, opening)
    assert wait_for_stored_answers(server, session, 1, within_s=_ANSWERED_WITHIN_S), (
        f"conversation {session!r} never stored its first answer, so no second "
        "device can open it"
    )
    host_a = _host_of(log, peer_a)

    second: Page = lifecycle_fault_pages()
    second_offers = OfferLog.watch(second)
    arm_offset = log.stat().st_size
    fired: dict[str, object] | None = None
    refused_second: list[str] = []
    with ServerEventCursor(log) as cursor:
        armed = drive_seam(server, "fail_promotion", "arm", session_id=session)
        try:
            _open_the_same_conversation(second, server, session)
            try:
                fired = cursor.wait_for_fields(
                    {
                        "event.name": "test_seam",
                        "operation": "fail_promotion",
                        "outcome": "fired",
                        "session_id": session,
                    },
                    timeout=_FIRED_WITHIN_S,
                ).record
            except TimeoutError:
                fired = None
            # Its recovery would offer again (js:5995), and closing it would announce
            # owner-left with no page id, which main applies to A (LD2, pre-S9).
            refused_second = silence_page(second)
        finally:
            # The replacement window's observation ends here: what the log gains
            # while the seam is released is not what was judged.
            observed_to = log.stat().st_size
            released = cleanup.release("fail_promotion", session_id=session)
    release_offset = log.stat().st_size

    window = records(log, arm_offset, release_offset)
    timeouts, expired_in_cleanup = seams_let_go_at_their_deadline(
        log, arm_offset, observed_to
    )
    if timeouts:
        void_carrier(
            "a seam let go at its deadline",
            {"released": timeouts, "window": window[-40:]},
            pending={},
            explains={},
        )
    fires = _named(
        window,
        **{
            "event.name": "test_seam",
            "operation": "fail_promotion",
            "outcome": "fired",
        },
    )
    retirements_of_a = _named(
        window, **{"event.name": "voice.retirement", "pc_id": peer_a}
    )
    measured: dict[str, object] = {
        "fired": [(r.get("pc_id"), r.get("service.instance.id")) for r in fires],
        "retirements_in_window": [
            (r.get("pc_id"), r.get("cause"), r.get("outcome"))
            for r in _named(window, **{"event.name": "voice.retirement"})
        ],
        "retirements_of_a": retirements_of_a,
        "second_device_offers": second_offers.urls,
        "second_device_offer_statuses": second_offers.statuses,
        "second_device_refused": refused_second,
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "peer_a": peer_a,
        "host_a": host_a,
        "first_fired": fired,
        "arm": armed,
        "release": released,
        "window_bytes": [arm_offset, release_offset],
        # Expired while an unanswered release was waited out: nothing judged changed.
        "seams_expired_in_cleanup": expired_in_cleanup,
    }
    print("[carrier2] " + json.dumps(measured | witness, default=str), flush=True)

    replaced_beside_a = bool(fires) and all(
        r.get("pc_id") != peer_a and r.get("service.instance.id") == host_a
        for r in fires
    )
    _replacement_gate(
        {"replacement_failed_beside_a": replaced_beside_a},
        measured=measured,
        witness=witness,
    )
    assert replaced_beside_a, (
        "no replacement for S failed to start beside A in A's worker, so the window "
        f"never held what this carrier asks about: {measured!r}"
    )
    _replacement_gate(
        {"a_not_retired": not retirements_of_a},
        measured=measured,
        witness=witness,
    )
    assert not retirements_of_a, (
        "a replacement that never started retired the conversation it was meant "
        f"to replace (I7: untouched until a commit): {retirements_of_a!r}"
    )

    expect(first.locator("#status")).to_have_text(
        "listening", timeout=CONNECT_CEILING_MS
    )
    next_offset = log.stat().st_size
    following = say_one_turn(first)
    wait_until_accepted(first, following)
    answered = wait_for_stored_answers(server, session, 2, within_s=_ANSWERED_WITHIN_S)
    attempts = _named(
        records(log, next_offset),
        **{
            "event.name": "llm.attempt_started",
            "operation": "reply",
            "turn_id": following,
        },
    )
    next_measured: dict[str, object] = {
        "answered_within_s": _ANSWERED_WITHIN_S if answered else None,
        "reply_attempt_peers": [r.get("pc_id") for r in attempts],
        "reply_attempt_hosts": [r.get("service.instance.id") for r in attempts],
    }
    next_witness = witness | {"turn_id": following}
    print("[carrier2] " + json.dumps(next_measured, default=str), flush=True)
    _next_gate(
        {"next_utterance_answered": answered},
        measured=next_measured,
        witness=next_witness,
    )
    assert answered, f"P1's next utterance was not answered: {next_measured!r}"
    in_a = [r.get("pc_id") for r in attempts] == [peer_a]
    _next_gate(
        {"next_utterance_answered_in_a": in_a},
        measured=next_measured,
        witness=next_witness,
    )
    assert in_a, f"P1's next utterance was not answered by A alone: {next_measured!r}"
    cleanup.judge()
