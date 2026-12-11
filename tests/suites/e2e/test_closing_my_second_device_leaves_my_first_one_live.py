"""I open the app on a second device, close it again, and my first device's conversation stays live.

C2 S9, the owed e2e (§5.1-5.2, LD2). Page P1 holds conversation S on peer A. Page P2,
a second device of the same owner, opens the app on S to read it, and never
connects. Closing P2 announces owner-left, as every page does on its way out
(app.js `notifyOwnerLeftServer`, on `pagehide`). That announcement is P2's, so it
names P2's page (`client_id`, `seq`), and main resolves it to P2's conversations:
none, since P2 never offered. A is P1's and must not notice: it is not retired,
and it answers P1's next utterance itself, in the same worker.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions (VOID, not RED).** Both workers quiescent before anything starts
(H7). P2 never offered (otherwise its own connection, not its close, is what the
window holds). P2's close reached main: the page sent its owner-left POST and the
server answered `POST /api/voice/disconnect` within `_HEARD_WITHIN_S`; a close that
announced nothing proves nothing about what an announcement does.

**Observation windows (G-17).**
- *Close*: from the `server.log` byte offset just before P2 navigates away to the
  offset just after main answers its owner-left POST. Every effect of that POST
  on A is logged before the answer: main awaits the worker's reply, and the
  worker decides A's fate (`voice.retirement`) before it replies.
  - `a_not_retired_by_the_close`: no `voice.retirement pc_id=A`. Reddening value:
    one such record, e.g. `outcome=departure_deliver cause=owner_left` — HEAD's
    owner-left carries no page id, so main applies it to the account's committed
    conversation, A (LD2). Positive witness: the window holds main's own answer to
    P2's POST (the precondition), so the capture saw the handling it judges.
- *Next utterance*: from the offset before P1's second press to the offset once S
  stores its second answer (inside the derived guard).
  - `next_utterance_answered`: the second answer is stored. Reddens if not.
  - `next_utterance_answered_by_a`: its `llm.attempt_started operation=reply`
    records name exactly `[A]`, in A's worker. Reddening value: any other peer
    (P1's recovery after a retired A), a second attempt, or another worker.
  - `a_never_retired`: no `voice.retirement pc_id=A` from the close window's start
    to this window's end. Positive witness: the reply attempts above, read from
    the same log over the same span.

**RED at HEAD** (`bc13f50`): `a_not_retired_by_the_close` — P2's owner-left names no
page, so main resolves it to A (`WorkerDispatcher._owner_left`, LD2).

**Mutation (G-14):** main resolves an unknown page as an absent one (LD2) →
`a_not_retired_by_the_close` RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Final
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Page, Request, expect

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    OfferLog,
    await_quiescence,
    peer_id,
    say_one_turn,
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
from tests.utils.server_events import JsonRecord, ServerEventCursor

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: A real decode, the capped model's answer and its voice, on a shared box.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: A keepalive POST from a page on its way out, and main's answer to it.
_HEARD_WITHIN_S: Final = 15.0
_DISCONNECT_PATH: Final = "/api/voice/disconnect"
_AC: Final = "C2-S9-second-device"
_CLAIM: Final = "closing-my-second-device-leaves-my-first-one-live"
_close_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="server.log offset just before P2 navigates away",
    end="server.log offset just after main answers P2's owner-left POST",
)
_next_gate = partial(
    print_gate_assertion,
    _AC,
    _CLAIM,
    start="server.log offset just before P1's second press",
    end=f"S stores its second answer (<= {_ANSWERED_WITHIN_S:g} s)",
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


def _hang_ups(page: Page) -> list[str]:
    """Every `/api/voice/disconnect` URL `page` sends from now on."""
    sent: list[str] = []

    def note(request: Request) -> None:
        if request.method == "POST" and urlsplit(request.url).path == _DISCONNECT_PATH:
            sent.append(request.url)

    page.on("request", note)
    return sent


def _announces_owner_left(url: str) -> bool:
    return parse_qs(urlsplit(url).query).get("owner_left") == ["true"]


def _answered_a_hang_up(record: JsonRecord) -> bool:
    return (
        record.get("event.name") == "api.request"
        and record.get("operation") == "POST"
        and record.get("http.route") == _DISCONNECT_PATH
    )


def _engaged(heard: JsonRecord | None, window: list[dict[str, Any]]) -> bool:
    """The lever engaged: main answered the owner-left 2xx, and resolved its page as
    one it never saw an offer from. A POST main refused (a 422 for a malformed `seq`)
    isolates nothing, whatever the browser announced."""
    if heard is None:
        return False
    status = heard.get("http.status")
    main = heard.get("service.instance.id")
    return (
        isinstance(status, int)
        and 200 <= status < 300
        and bool(
            _named(
                window,
                **{
                    "event.name": "voice.owner_left",
                    "outcome": "unknown_page",
                    "service.instance.id": main,
                },
            )
        )
    )


def _read_without_connecting(page: Page, server: str, session_id: str) -> None:
    """Open S on a second device the way a tapped notification does, and only read it."""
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


def test_closing_my_second_device_leaves_my_first_one_live(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    await_quiescence(server, workers=_WORKERS)

    first = lifecycle_fault_pages()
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

    second = lifecycle_fault_pages()
    second_offers = OfferLog.watch(second)
    hang_ups = _hang_ups(second)
    _read_without_connecting(second, server, session)

    close_offset = log.stat().st_size
    heard: JsonRecord | None = None
    with ServerEventCursor(log) as cursor:
        second.goto("about:blank")
        try:
            heard = cursor.wait_for(_answered_a_hang_up, timeout=_HEARD_WITHIN_S).record
        except TimeoutError:
            heard = None
    heard_offset = log.stat().st_size

    close_window = records(log, close_offset, heard_offset)
    retired_by_the_close = _named(
        close_window, **{"event.name": "voice.retirement", "pc_id": peer_a}
    )
    announced = [url for url in hang_ups if _announces_owner_left(url)]
    measured: dict[str, object] = {
        "retirements_of_a": [
            (r.get("outcome"), r.get("cause")) for r in retired_by_the_close
        ],
        "owner_left_outcomes": [
            (r.get("outcome"), r.get("service.instance.id"))
            for r in _named(close_window, **{"event.name": "voice.owner_left"})
        ],
        "second_device_hang_ups": hang_ups,
        "second_device_offers": second_offers.urls,
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "peer_a": peer_a,
        "host_a": host_a,
        "main_answered": heard,
        "window_bytes": [close_offset, heard_offset],
    }
    print("[second-device] " + json.dumps(measured | witness, default=str), flush=True)
    pending = {"a_not_retired_by_the_close": not retired_by_the_close}
    if second_offers.urls:
        void_carrier(
            "the second device offered, so its own connection is in the window",
            measured | witness,
            pending=pending,
            explains={
                "a_not_retired_by_the_close": "a commit of the second device's own "
                "offer retires A as its replacement, whatever its close does"
            },
        )
    if not announced or not _engaged(heard, close_window):
        void_carrier(
            "the second device's close never reached main as an owner-left POST "
            "main accepted and resolved as an unknown page",
            measured | witness,
            pending=pending,
            explains={},
        )
    _close_gate(pending, measured=measured, witness=witness)
    assert not retired_by_the_close, (
        "closing the second device retired the first device's conversation: "
        f"{measured!r}"
    )

    expect(first.locator("#status")).to_have_text(
        "listening", timeout=CONNECT_CEILING_MS
    )
    next_offset = log.stat().st_size
    following = say_one_turn(first)
    wait_until_accepted(first, following)
    answered = wait_for_stored_answers(server, session, 2, within_s=_ANSWERED_WITHIN_S)
    end_offset = log.stat().st_size
    attempts = _named(
        records(log, next_offset, end_offset),
        **{
            "event.name": "llm.attempt_started",
            "operation": "reply",
            "turn_id": following,
        },
    )
    retired_ever = _named(
        records(log, close_offset, end_offset),
        **{"event.name": "voice.retirement", "pc_id": peer_a},
    )
    next_measured: dict[str, object] = {
        "answered_within_s": _ANSWERED_WITHIN_S if answered else None,
        "reply_attempts": [
            (r.get("pc_id"), r.get("service.instance.id")) for r in attempts
        ],
        "retirements_of_a": [(r.get("outcome"), r.get("cause")) for r in retired_ever],
    }
    next_witness = witness | {"turn_id": following, "end_offset": end_offset}
    print("[second-device] " + json.dumps(next_measured, default=str), flush=True)
    _next_gate(
        {"next_utterance_answered": answered},
        measured=next_measured,
        witness=next_witness,
    )
    assert answered, f"P1's next utterance was not answered: {next_measured!r}"
    by_a = [(r.get("pc_id"), r.get("service.instance.id")) for r in attempts] == [
        (peer_a, host_a)
    ]
    _next_gate(
        {"next_utterance_answered_by_a": by_a},
        measured=next_measured,
        witness=next_witness,
    )
    assert by_a, (
        f"P1's next utterance was not answered by A alone, in A's worker: "
        f"{next_measured!r}"
    )
    never_retired = bool(attempts) and not retired_ever
    _next_gate(
        {"a_never_retired": never_retired},
        measured=next_measured,
        witness=next_witness,
    )
    assert never_retired, (
        f"A was retired after the second device closed: {next_measured!r}"
    )
