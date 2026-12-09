"""I hide the app while my reconnection is still being promoted, and my answer still reaches me.

C2 carrier 4 (S9, §5.1-5.3, LD7, T5d). Page P1 holds conversation S on peer A, which
has answered once and is idle. P1 hides and comes back, so the page reconnects:
B, for S (§4 rule 2). The `barrier` seam, keyed by P1's page id (`client_id`),
parks B between main's `commit` and the worker's `committed` (H6). Held there, P1
says U on B, then hides again. The page is suspended rather than closed: its
hang-ups and peer closes never leave it (the lever below), as a phone's frozen
renderer behaves (js `pagehide`; spec 2026-08-17). So the owner-left POST is the
only word the server gets, and it names P1's page. Main resolves it to P1's
conversations, B among them, mid-promotion (§5.2); B owes U, so its owner-left is
deferred to its commit, where it is installed as a departure (T5d): it answers U
and main pushes the answer at once.

Real Chrome, real push and real models on `lifecycle_fault_server` (H5).

**Lever.** Before the second hide, the page's `/api/voice/disconnect` POSTs other
than owner-left fail as a lost network would and are recorded, and
`RTCPeerConnection.close` / `RTCDataChannel.close` do nothing and are counted. Both
in the page: a hidden page's hang-up is a `keepalive` fetch, which `page.route`
never intercepts (measured at HEAD: the teardown POST reached main and stopped B,
`hang_ups_aborted: []`). VOID if the page never tried to close anything
(`closes_suppressed == 0`): the suspension was never put to it; VOID too if a
hang-up still reached main (`voice.retirement pc_id=B cause=disconnect`).

**Preconditions (VOID, not RED).** Both workers quiescent first (H7). The push
subscription reached this server. B was parked at the barrier: a `test_seam
barrier outcome=held` for a peer of S other than A. P1's owner-left POST reached
main while B was parked. No `voice.owner_left outcome=client_closed_peer` for B
before the server itself ended B or U's answer landed (the server must not
have learnt of the hide from the peer; a peer the server closes reports its own
close too). The seam was released
by the carrier, never `released_by_timeout`.

**Observation window (G-17).** From the `server.log` offset before the barrier is
armed to the offset once U's answer is stored within the derived guard and its
push has been logged (≤ 30 s past the answer's `llm.attempt` success: main logs it
once the FCM send returns).
- `owner_left_reached_my_conversation`: no `voice.owner_left` with outcome in
  {`explicit_signal_no_peer`, `unknown_page`} after the second hide. Reddening
  value: `explicit_signal_no_peer` — HEAD resolves an owner-left to the account's
  committed conversation (LD2), and B is not committed while it is parked.
- `one_answer_for_u`: S stores exactly two answers (the opening's and U's), and
  U has exactly one `llm.attempt_started operation=reply`. Reddens on 0 or 2.
- `u_pushed_once_successfully`: exactly one `voice.answer_push` naming U,
  `outcome=success`, `count >= 1`. Reddening value: none — B answers U as a live
  conversation whose owner is gone, and nothing pushes it.

**RED at HEAD** (`bc13f50`) for AC-8's reason: the hide's owner-left resolves to no
conversation (`explicit_signal_no_peer`), and the push exists only on the detach
paths.

**Mutation (G-14):** `owes()` = ∅ for a PROMOTING/COMMITTING slot → B stops instead
of departing, nothing answers U → `one_answer_for_u` and `u_pushed_once_successfully`
RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    await_quiescence,
    drive_seam,
    peer_id,
    say_one_turn,
    stored_answers,
    void_carrier,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push import (
    _subscribe_to_real_push,  # pyright: ignore[reportPrivateUsage]
    server_accepted_subscription,
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.server_events import JsonRecord, ServerEventCursor

if TYPE_CHECKING:
    from playwright.sync_api import CDPSession

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: A real decode, the capped model's answer and its voice, on a shared box.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: AC-8b's whole reply-to-push budget; the send is logged once FCM answered.
_PUSHED_WITHIN_S: Final = 30.0
#: The barrier's own ceiling (H6); the carrier releases it well before.
_BARRIER_DEADLINE_S: Final = 30.0
#: The page comes back, reconnects, and its build reaches the commit.
_PARKED_WITHIN_S: Final = 20.0
#: A keepalive POST from a hidden page, and main's answer to it.
_HEARD_WITHIN_S: Final = 10.0
_DISCONNECT_PATH: Final = "/api/voice/disconnect"
#: What resolving an owner-left to nobody is called, by main or a worker.
_RESOLVED_TO_NOBODY: Final = frozenset({"explicit_signal_no_peer", "unknown_page"})
_AC: Final = "C2-carrier-4"
_gate = partial(
    print_gate_assertion,
    _AC,
    "hiding-while-my-reconnection-is-promoted-keeps-my-answer",
    start="server.log offset just before the barrier is armed for P1",
    end=f"U's answer stored (<= {_ANSWERED_WITHIN_S:g} s after release) and push logged (<= 30 s)",
)

#: The lever: a page whose renderer is frozen closes nothing, and says nothing.
_SUSPEND: Final = """(path) => {
  window.__closesSuppressed = 0;
  window.__hangUpsSuppressed = [];
  const swallow = function () { window.__closesSuppressed += 1; };
  for (const owner of [RTCPeerConnection, RTCDataChannel]) {
    let prototype = owner.prototype;
    while (prototype && prototype !== Object.prototype) {
      if (Object.prototype.hasOwnProperty.call(prototype, "close")) {
        prototype.close = swallow;
      }
      prototype = Object.getPrototypeOf(prototype);
    }
  }
  const send = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.pathname === path && url.searchParams.get("owner_left") !== "true") {
      window.__hangUpsSuppressed.push(url.href);
      return Promise.reject(new TypeError("Failed to fetch"));
    }
    return send(input, init);
  };
}"""


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _suspend(page: Page) -> None:
    """From now on the page closes nothing, and only its owner-left POST leaves it."""
    page.evaluate(_SUSPEND, _DISCONNECT_PATH)


def _parked(session_id: str, peer_a: str) -> Callable[[JsonRecord], bool]:
    def held(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "test_seam"
            and record.get("operation") == "barrier"
            and record.get("outcome") == "held"
            and record.get("session_id") == session_id
            and record.get("pc_id") != peer_a
        )

    return held


def _answered_an_owner_left(record: JsonRecord) -> bool:
    return (
        record.get("event.name") == "api.request"
        and record.get("operation") == "POST"
        and record.get("http.route") == _DISCONNECT_PATH
    )


def _at(record: JsonRecord) -> str:
    """ISO-8601 with a fixed width and zone, so it orders as a string."""
    return str(record["timestamp"])


def _one_push_success(pushes: list[dict[str, Any]]) -> bool:
    if len(pushes) != 1:
        return False
    count = pushes[0].get("count")
    return (
        pushes[0].get("outcome") == "success" and isinstance(count, int) and count >= 1
    )


def _names(record: dict[str, Any], turn_id: str) -> bool:
    turns = record.get("turn_ids")
    return record.get("turn_id") == turn_id or (
        isinstance(turns, list) and turn_id in turns
    )


def test_hiding_while_my_reconnection_is_promoted_keeps_my_answer(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)

    page = lifecycle_fault_pages()
    endpoint = _subscribe_to_real_push(page, server, log)
    if not server_accepted_subscription(log):
        void_carrier(
            "this server never took the subscription the push is meant to reach",
            {"endpoint": endpoint},
            pending={},
            explains={},
        )
    page.goto("about:blank")
    offers = OfferLog.watch(page)
    open_empty_conversation(page, server)
    session = current_session_id(page)
    peer_a = peer_id(page)
    client_id = offers.client_id()
    opening = say_one_turn(page)
    wait_until_accepted(page, opening)
    assert wait_for_stored_answers(server, session, 1, within_s=_ANSWERED_WITHIN_S), (
        f"conversation {session!r} never stored its first answer, so A never idled"
    )

    start_offset = log.stat().st_size
    parked: JsonRecord | None = None
    heard: JsonRecord | None = None
    hidden_offset: int | None = None
    turn: str | None = None
    mechanisms: list[str] = []
    visibility: CDPSession | None = None
    with ServerEventCursor(log) as cursor:
        armed = drive_seam(
            server,
            "barrier",
            "arm",
            client_id=client_id,
            deadline_s=_BARRIER_DEADLINE_S,
        )
        try:
            # B: P1 comes back to S, and its build is parked at the commit.
            visibility, mechanism = hide_page(page)
            mechanisms.append(mechanism)
            show_page(page, visibility)
            visibility = None
            try:
                parked = cursor.wait_for(
                    _parked(session, peer_a), timeout=_PARKED_WITHIN_S
                ).record
            except TimeoutError:
                parked = None
            if parked is not None:
                turn = say_one_turn(page)
                _suspend(page)
                hidden_offset = log.stat().st_size
                visibility, mechanism = hide_page(page)
                mechanisms.append(mechanism)
                try:
                    heard = cursor.wait_for(
                        _answered_an_owner_left, timeout=_HEARD_WITHIN_S
                    ).record
                except TimeoutError:
                    heard = None
        finally:
            released = cleanup.release("barrier", client_id=client_id)
        answered = turn is not None and wait_for_stored_answers(
            server, session, 2, within_s=_ANSWERED_WITHIN_S
        )
        landed: JsonRecord | None = None
        if answered and turn is not None:
            try:
                landed = cursor.wait_for_fields(
                    {
                        "event.name": "llm.attempt",
                        "operation": "reply",
                        "outcome": "success",
                        "turn_id": turn,
                    },
                    timeout=_PUSHED_WITHIN_S,
                ).record
                cursor.wait_for(
                    lambda record: (
                        record.get("event.name") == "voice.answer_push"
                        and _names(record, turn)
                    ),
                    timeout=_PUSHED_WITHIN_S,
                )
            except TimeoutError:
                pass  # no push at all is a red, judged below with the rest
    end_offset = log.stat().st_size
    closes_suppressed = page.evaluate("() => window.__closesSuppressed ?? 0")
    hang_ups_suppressed = page.evaluate("() => window.__hangUpsSuppressed ?? []")

    window = records(log, start_offset, end_offset)
    after_hide = (
        [] if hidden_offset is None else records(log, hidden_offset, end_offset)
    )
    peer_b = None if parked is None else parked.get("pc_id")
    owner_left = [
        (r.get("outcome"), r.get("pc_id"), r.get("service.instance.id"))
        for r in _named(after_hide, **{"event.name": "voice.owner_left"})
    ]
    attempts = (
        []
        if turn is None
        else _named(
            window,
            **{
                "event.name": "llm.attempt_started",
                "operation": "reply",
                "turn_id": turn,
            },
        )
    )
    pushes = (
        []
        if turn is None
        else [
            record
            for record in _named(window, **{"event.name": "voice.answer_push"})
            if _names(record, turn)
        ]
    )
    measured: dict[str, object] = {
        "owner_left_after_hide": owner_left,
        "answers": stored_answers(server, session),
        "reply_attempts": [
            (r.get("pc_id"), r.get("service.instance.id")) for r in attempts
        ],
        "pushes": [
            {k: p.get(k) for k in ("outcome", "count", "operation", "landing_id")}
            for p in pushes
        ],
        "closes_suppressed": closes_suppressed,
        "hang_ups_suppressed": hang_ups_suppressed,
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "peer_a": peer_a,
        "peer_b": peer_b,
        "client_id": client_id,
        "turn_id": turn,
        "parked": parked,
        "main_answered_owner_left": heard,
        "visibility": mechanisms,
        "arm": armed,
        "release": released,
        "window_bytes": [start_offset, hidden_offset, end_offset],
    }
    print("[carrier4] " + json.dumps(measured | witness, default=str), flush=True)

    resolved = not any(outcome in _RESOLVED_TO_NOBODY for outcome, _, _ in owner_left)
    one_answer = measured["answers"] == 2 and len(attempts) == 1
    pushed = _one_push_success(pushes)
    pending = {
        "owner_left_reached_my_conversation": resolved,
        "one_answer_for_u": one_answer,
        "u_pushed_once_successfully": pushed,
    }
    timeouts = _named(
        window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}
    )
    retirements_of_b = _named(
        window, **{"event.name": "voice.retirement", "pc_id": peer_b}
    )
    # A plain hang-up the lever should have held, which reached main and ended B.
    hung_up = [r for r in retirements_of_b if r.get("cause") == "disconnect"]
    # Only before the server ended B itself, or U landed: a peer it closes reports so.
    ended_b = [_at(record) for record in retirements_of_b] + (
        [] if landed is None else [_at(landed)]
    )
    closed_by_peer = [
        record
        for record in _named(
            window,
            **{
                "event.name": "voice.owner_left",
                "outcome": "client_closed_peer",
                "pc_id": peer_b,
            },
        )
        if not ended_b or _at(record) < min(ended_b)
    ]
    no_stimulus = "the window never held a hidden page whose reconnection was parked"
    if timeouts:
        void_carrier(
            "the barrier let go at its deadline",
            measured | witness | {"released": timeouts},
            pending=pending,
            explains=dict.fromkeys(pending, "B committed at the deadline, not on cue"),
        )
    if parked is None or turn is None or heard is None:
        void_carrier(
            "the reconnection was never parked, or the hide never reached main",
            measured | witness,
            pending=pending,
            explains=dict.fromkeys(pending, no_stimulus),
        )
    if not closes_suppressed or closed_by_peer or hung_up:
        void_carrier(
            "the lever never engaged: the page closed nothing, B's peer closed, or a "
            "hang-up reached main",
            measured | witness | {"closed_by_peer": closed_by_peer, "hung_up": hung_up},
            pending=pending,
            explains=dict.fromkeys(
                pending, "the server learnt of the hide from the peer, not the POST"
            ),
        )
    for name, conjunct in pending.items():
        _gate({name: conjunct}, measured=measured, witness=witness)
        assert conjunct, f"{name} does not hold: {measured!r}"
    cleanup.judge()
