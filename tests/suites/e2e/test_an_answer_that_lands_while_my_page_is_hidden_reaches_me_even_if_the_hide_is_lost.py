"""An answer that lands while my page is hidden reaches me, even if the hide never got out.

C2 carrier 5 (S10, §5.4, LD3, R30 H). Page P holds conversation S on peer A. P says
U, and while U's answer is being written P goes hidden, and the hide never leaves the
page: its renderer delivers no `visibilitychange` or `pagehide` to the app, as a
frozen phone renderer does (js `pagehide`; spec 2026-08-17), so neither the owner-left
POST nor a peer close reaches the server (the lever below). Main therefore still
counts A as attended when U's answer lands. P declared `answer_shown` support, so
main sends it `show` and pushes unless P acks within T_show = 3 s. P is hidden, so it
does not ack, and main pushes at the deadline.

Real Chrome, real push and real models on `lifecycle_fault_server` (H5).

**Lever.** Before the hide, `visibilitychange` and `pagehide` are stopped at the
window in the capture phase, so no app listener runs; every `/api/voice/disconnect`
POST fails as a lost network would and is recorded; `RTCPeerConnection.close` and
`RTCDataChannel.close` do nothing. VOID if the hide never reached the page
(`lifecycle_swallowed == 0`), or if the server heard of it anyway: a
`voice.owner_left` after the hide, or A's peer reported closed.

**Preconditions (VOID, not RED).** Both workers quiescent first (H7). The push
subscription reached this server. U's answer was archived after the hide
(`voice.reply_archived turn_id=U`): an answer finished before it says nothing here.

**Observation window (G-17).** From the `server.log` offset before U is said to the
offset once main has logged U's push (<= `_PUSHED_WITHIN_S` after U's landing, AC-8b's
30 s; the push is logged once FCM answered) or that wait ran out.
- `my_hidden_page_was_asked_to_show_it`: main's `voice.answer_landed` naming U says
  `show`, to one page. Reddening value: `push` (main ignored the page attending it)
  or none (main never decided, as at HEAD).
- `u_pushed_once_successfully`: exactly one `voice.answer_push` naming U,
  `outcome=success`, `count >= 1`. Reddening value: none, as at HEAD: no detach path
  fires, and a landing on a live slot pushes nothing.
- `pushed_at_the_show_deadline`: that push started no sooner than T_show after the
  landing (less 50 ms of timestamp grain) and was logged within T_show + 27 s of it
  (AC-8b's 30 s, less T_show). Reddening value: started at the landing (no deadline
  waited for), or no push.

**RED at HEAD** (`3a8bd00`): no detach path fires, so nothing pushes U.

**Mutations (G-14):** the page acks while hidden -> no push -> `u_pushed_once_successfully`
RED; no T_show deadline -> the landing waits on an ack that never comes -> RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Final

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.carrier_guards import (
    model_start_observation_s,
    recognized_reply_observation_s,
)
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    await_quiescence,
    peer_id,
    say_one_turn,
    void_carrier,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_an_answer_that_lands_while_the_app_is_hidden_reaches_the_owner_as_a_push import (
    _subscribe_to_real_push,  # pyright: ignore[reportPrivateUsage]
    server_accepted_subscription,
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.deadline import declared_wait
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.server_events import JsonRecord, ServerEventCursor

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: A real decode, the capped model's answer and its voice, on a shared box.
_ANSWERED_WITHIN_S: Final = recognized_reply_observation_s()
#: The reply starting, which is when the page hides.
_STARTED_WITHIN_S: Final = model_start_observation_s()
#: AC-8b's whole reply-to-push budget; the send is logged once FCM answered.
_PUSHED_WITHIN_S: Final = 30.0
#: Main's show deadline (§5.4), spelled here rather than imported from the ledger.
_T_SHOW_S: Final = 3.0
#: What AC-8b leaves the send and FCM once the page has had its T_show.
_DELIVERY_S: Final = 27.0
#: Server timestamps carry milliseconds; the send's own start is derived from two.
_GRAIN_S: Final = 0.05
_DISCONNECT_PATH: Final = "/api/voice/disconnect"
_AC: Final = "C2-carrier-5"
_gate = partial(
    print_gate_assertion,
    _AC,
    "an-answer-that-lands-while-my-page-is-hidden-reaches-me-even-if-the-hide-is-lost",
    start="server.log offset just before U is said",
    end="U's push logged (<= 30 s after its landing) or that wait ran out",
)

#: The lever: a renderer that never tells the app it was hidden, closes nothing, and
#: whose every hang-up is lost on the way.
_HIDE_NEVER_GETS_OUT: Final = """(path) => {
  window.__lifecycleSwallowed = 0;
  window.__closesSuppressed = 0;
  window.__hangUpsSuppressed = [];
  const swallow = (event) => {
    event.stopImmediatePropagation();
    window.__lifecycleSwallowed += 1;
  };
  window.addEventListener("visibilitychange", swallow, true);
  window.addEventListener("pagehide", swallow, true);
  const close = function () { window.__closesSuppressed += 1; };
  for (const owner of [RTCPeerConnection, RTCDataChannel]) {
    let prototype = owner.prototype;
    while (prototype && prototype !== Object.prototype) {
      if (Object.prototype.hasOwnProperty.call(prototype, "close")) {
        prototype.close = close;
      }
      prototype = Object.getPrototypeOf(prototype);
    }
  }
  const send = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (url.pathname === path) {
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


def _names(record: dict[str, Any], turn_id: str) -> bool:
    turns = record.get("turn_ids")
    return record.get("turn_id") == turn_id or (
        isinstance(turns, list) and turn_id in turns
    )


def _epoch(record: dict[str, Any]) -> float:
    """An aware server timestamp, as seconds since the epoch."""
    stamped = record["timestamp"]
    assert isinstance(stamped, str), f"missing server timestamp: {record!r}"
    moment = datetime.fromisoformat(stamped.replace("Z", "+00:00"))
    assert moment.tzinfo is not None, f"naive server timestamp: {stamped!r}"
    return moment.timestamp()


def _one_push_success(pushes: list[dict[str, Any]]) -> bool:
    if len(pushes) != 1:
        return False
    count = pushes[0].get("count")
    return (
        pushes[0].get("outcome") == "success" and isinstance(count, int) and count >= 1
    )


def _starting(turn_id: str) -> Callable[[JsonRecord], bool]:
    def started(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "llm.attempt_started"
            and record.get("operation") == "reply"
            and record.get("turn_id") == turn_id
        )

    return started


def test_an_answer_that_lands_while_my_page_is_hidden_reaches_me_even_if_the_hide_is_lost(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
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
    open_empty_conversation(page, server)
    session = current_session_id(page)
    peer_a = peer_id(page)

    start_offset = log.stat().st_size
    hidden_offset: int | None = None
    mechanism: str | None = None
    archived: JsonRecord | None = None
    landed: JsonRecord | None = None
    with ServerEventCursor(log) as cursor:
        turn = say_one_turn(page)
        wait_until_accepted(page, turn)
        try:
            with declared_wait(_STARTED_WITHIN_S + BROWSER_COMMAND_TIMEOUT_S, "U's reply started"):
                cursor.wait_for(_starting(turn), timeout=_STARTED_WITHIN_S)
            started = True
        except TimeoutError:
            started = False
        if started:
            page.evaluate(_HIDE_NEVER_GETS_OUT, _DISCONNECT_PATH)
            hidden_offset = log.stat().st_size
            # Never shown again: the page stays hidden for the rest of the window.
            _, mechanism = hide_page(page)
            if wait_for_stored_answers(server, session, 1, within_s=_ANSWERED_WITHIN_S):
                try:
                    archived = cursor.wait_for_fields(
                        {"event.name": "voice.reply_archived", "turn_id": turn},
                        timeout=_PUSHED_WITHIN_S,
                    ).record
                    landed = cursor.wait_for(
                        lambda record: (
                            record.get("event.name") == "voice.answer_landed"
                            and _names(record, turn)
                        ),
                        timeout=_PUSHED_WITHIN_S,
                    ).record
                except TimeoutError:
                    pass  # no landing decision is a red, judged below
                try:
                    cursor.wait_for(
                        lambda record: (
                            record.get("event.name") == "voice.answer_push"
                            and _names(record, turn)
                        ),
                        timeout=_PUSHED_WITHIN_S,
                    )
                except TimeoutError:
                    pass  # no push at all is a red, judged below
    end_offset = log.stat().st_size
    swallowed = page.evaluate("() => window.__lifecycleSwallowed ?? 0")
    closes_suppressed = page.evaluate("() => window.__closesSuppressed ?? 0")
    hang_ups_suppressed = page.evaluate("() => window.__hangUpsSuppressed ?? []")

    window = records(log, start_offset, end_offset)
    after_hide = (
        [] if hidden_offset is None else records(log, hidden_offset, end_offset)
    )
    owner_left = [
        (r.get("outcome"), r.get("pc_id"), r.get("service.instance.id"))
        for r in _named(after_hide, **{"event.name": "voice.owner_left"})
    ]
    closed_by_peer = _named(
        after_hide,
        **{
            "event.name": "voice.owner_left",
            "outcome": "client_closed_peer",
            "pc_id": peer_a,
        },
    )
    decisions = [
        record
        for record in _named(window, **{"event.name": "voice.answer_landed"})
        if _names(record, turn)
    ]
    acks = [
        record
        for record in _named(window, **{"event.name": "voice.answer_shown"})
        if decisions and record.get("landing_id") == decisions[0].get("landing_id")
    ]
    pushes = [
        record
        for record in _named(window, **{"event.name": "voice.answer_push"})
        if _names(record, turn)
    ]
    since_landing = (
        None
        if landed is None or len(pushes) != 1
        else {
            "started_s": _epoch(pushes[0])
            - float(pushes[0].get("duration_ms") or 0.0) / 1000
            - _epoch(landed),
            "logged_s": _epoch(pushes[0]) - _epoch(landed),
        }
    )
    measured: dict[str, object] = {
        "decisions": [(r.get("outcome"), r.get("count")) for r in decisions],
        "acks": [r.get("outcome") for r in acks],
        "pushes": [
            {k: p.get(k) for k in ("outcome", "count", "landing_id", "duration_ms")}
            for p in pushes
        ],
        "push_since_landing_s": since_landing,
        "owner_left_after_hide": owner_left,
        "lifecycle_swallowed": swallowed,
        "closes_suppressed": closes_suppressed,
        "hang_ups_suppressed": hang_ups_suppressed,
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "peer_a": peer_a,
        "turn_id": turn,
        "visibility": mechanism,
        "archived": None if archived is None else archived.get("timestamp"),
        "landed": None if landed is None else landed.get("timestamp"),
        "window_bytes": [start_offset, hidden_offset, end_offset],
        "reddening": {
            "my_hidden_page_was_asked_to_show_it": "push, inferred_shown or none",
            "u_pushed_once_successfully": "no push, or two",
            "pushed_at_the_show_deadline": f"started_s < {_T_SHOW_S - _GRAIN_S}",
        },
    }
    print("[carrier5] " + json.dumps(measured | witness, default=str), flush=True)

    asked = [(r.get("outcome"), r.get("count")) for r in decisions] == [("show", 1)]
    pushed = _one_push_success(pushes)
    on_time = since_landing is not None and (
        since_landing["started_s"] >= _T_SHOW_S - _GRAIN_S
        and since_landing["logged_s"] <= _T_SHOW_S + _DELIVERY_S
    )
    pending = {
        "my_hidden_page_was_asked_to_show_it": asked,
        "u_pushed_once_successfully": pushed,
        "pushed_at_the_show_deadline": on_time,
    }
    no_stimulus = "the window never held an answer landing on a hidden page"
    if not started or hidden_offset is None:
        void_carrier(
            "U's reply never started, so the page never hid while it was written",
            measured | witness,
            pending=pending,
            explains=dict.fromkeys(pending, no_stimulus),
        )
    if not swallowed or owner_left or closed_by_peer:
        void_carrier(
            "the lever never engaged: the hide never reached the page, or the server "
            "heard of it anyway",
            measured | witness | {"closed_by_peer": closed_by_peer},
            pending=pending,
            explains=dict.fromkeys(
                pending, "the server learnt of the hide, so attendance was not tested"
            ),
        )
    archived_after_hide = _named(
        after_hide, **{"event.name": "voice.reply_archived", "turn_id": turn}
    )
    if archived is not None and not archived_after_hide:
        void_carrier(
            "U's answer was archived before the page hid",
            measured | witness,
            pending=pending,
            explains=dict.fromkeys(pending, "the answer landed on a page in view"),
        )
    for name, conjunct in pending.items():
        _gate({name: conjunct}, measured=measured, witness=witness)
        assert conjunct, f"{name} does not hold: {measured!r}"
