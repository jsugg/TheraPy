"""My return shows the answer my hidden page owed: it comes once, from where I said it.

C2 carrier 6, rewritten for R34 (T12 retired: a same-session return never revokes
live work). Page P holds conversation S on peer A and says U. A writes U's answer,
and the `hold_before_canonical_commit` seam, armed for S, holds it on A's loop just
before its canonical commit: the reply exists and is stored nowhere (witness
`test_seam held pc_id=A turn_id=U`). P hides and comes back, so P offers S again on
peer B, and B commits (T5b): A is retired and departs owing U, its work untouched.
Then the carrier disarms the seam: A commits and lands U's answer, and main shows the
landing to B, the session's attending page (S10, `cross_slot`). P is visible and not
in focus mode, so it draws the reply in its transcript and acks it (R32): no push is
owed for U, and the reply is on P's screen with its audio.

Real Chrome, real push and real models on `lifecycle_fault_server` (H5).

**Preconditions (VOID, not RED).** Both workers quiescent first (H7). The push
subscription reached this server. The seam held A's answer for U (`held`), and P's
return was committed on a peer other than A (`voice.peer_promotion
commit_round_trip`); otherwise the window never held a return beside an answer in
flight. No seam let go at its deadline (`released_by_timeout`).

**Observation window (G-17).** From the `server.log` offset before U is said to the
offset once main has decided U's landing and a push of it, had one been owed, would
have been logged: T_show (3 s) plus `_PUSH_LOGGED_WITHIN_S` after the landing, or
the bound on each wait ran out. The page is read once that window has closed.
- `u_committed_once_by_a`: the `pc_id`s of every `voice.reply_committed` naming U
  are exactly `[A]`. Reddening value: `[B]` (`ae1acd1`: T12 revokes A and B answers
  U), `[]`, or two. It is the positive witness for the absence below.
- `a_hold_never_cancelled`: no `test_seam hold_before_canonical_commit
  outcome=cancelled pc_id=A turn_id=U`. Reddening value: one (A's work revoked).
- `one_stored_answer`: the session stores exactly one assistant turn. Reddening
  value: 0 or 2.
- `u_landing_shown_to_b`: main's `voice.answer_landed` for U decided `show` to one
  page: the positive witness for the push's absence. Reddening value: anything else.
- `b_acked_shown`: `voice.answer_shown` outcomes in the window are `["shown"]`, the
  only page shown being B's. Reddening value: none, or `late_shown`/`unexpected`.
- `no_push_for_u`: no `voice.answer_push` names U. Reddening value: one or more.
- `reply_playable_on_b`: P, on peer B, shows U's stored reply in its transcript with
  its audio, and that audio answers 200 with a non-empty audio body. Reddening
  value: not drawn, no audio URL, or an audio fetch that fails.

**RED at `ae1acd1`** (T12): A's held answer is cancelled and B commits U.

**Single mutation:** a `same_session` retire revokes the retired conversation's work
-> A never commits -> RED on `u_committed_once_by_a`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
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
_SEAM: Final = "hold_before_canonical_commit"
#: Under the seam's 300 s ceiling (H6), past every wait it spans: the hold and the
#: return. The carrier disarms it first.
_SEAM_DEADLINE_S: Final = 240.0
#: A real decode and the capped model's answer, on a shared box: the hold is reached.
_HELD_WITHIN_S: Final = 150.0
#: The page's return offered, connected, built and committed.
_RETURN_COMMITTED_WITHIN_S: Final = 30.0
#: Once let go, A stores its written answer and speaks it.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: From the stored answer to its commit, landing and the page's ack being logged.
_LANDED_WITHIN_S: Final = 60.0
#: Main's show deadline (§5.4), spelled here rather than imported from the ledger.
_T_SHOW_S: Final = 3.0
#: A push decided at the deadline is logged once FCM answered.
_PUSH_LOGGED_WITHIN_S: Final = 12.0
#: The page draws the reply it was shown: a read of its conversation, then a render.
_DRAWN_WITHIN_MS: Final = 10_000
_AC: Final = "C2-carrier-6"
_gate = partial(
    print_gate_assertion,
    _AC,
    "my-return-shows-the-answer-my-hidden-page-owed",
    start="server.log offset just before U is said",
    end="U's landing decided and T_show + 12 s past it, or a wait's bound ran out",
)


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


def _seam_record(
    outcome: str, pc_id: str, turn_id: str
) -> Callable[[JsonRecord], bool]:
    def matches(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "test_seam"
            and record.get("operation") == _SEAM
            and record.get("outcome") == outcome
            and record.get("pc_id") == pc_id
            and record.get("turn_id") == turn_id
        )

    return matches


def _a_return_committed(peer_a: str) -> Callable[[JsonRecord], bool]:
    def committed(record: JsonRecord) -> bool:
        pc_id = record.get("pc_id")
        return (
            record.get("event.name") == "voice.peer_promotion"
            and record.get("operation") == "commit_round_trip"
            and isinstance(pc_id, str)
            and pc_id != peer_a
        )

    return committed


def _event_naming(name: str, turn_id: str) -> Callable[[JsonRecord], bool]:
    def matches(record: JsonRecord) -> bool:
        return record.get("event.name") == name and _names(record, turn_id)

    return matches


def _ids(value: object) -> list[int]:
    """A logged id list: the log joins a tuple field with commas (`"7,8"`)."""
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        return [int(part) for part in value.split(",") if part.strip().isdigit()]
    return []


def _reply_on_screen(
    page: Page, session: str, reply_id: int | None
) -> dict[str, object]:
    """What P shows of U's stored reply: drawn in its transcript, its audio, and that
    audio as the page itself fetches it."""
    if reply_id is None:
        return {"drawn": False, "reason": "no committed reply id"}
    try:
        page.wait_for_function(
            """([sessionId, turnId]) => [...document.querySelectorAll('.msg.assistant')]
                .some((m) => m.dataset.sessionId === sessionId
                    && m.dataset.turnId === turnId)""",
            arg=[session, str(reply_id)],
            timeout=_DRAWN_WITHIN_MS,
        )
    except PlaywrightTimeoutError:
        return {"drawn": False, "reason": "not drawn within the bound"}
    return cast(
        "dict[str, object]",
        page.evaluate(
            """async ([sessionId, turnId]) => {
                const message = [...document.querySelectorAll('.msg.assistant')].find(
                    (m) => m.dataset.sessionId === sessionId && m.dataset.turnId === turnId,
                );
                const url = message?.dataset.audioUrl
                    || message?.querySelector('button.play-button')?.dataset.audioUrl
                    || null;
                if (!url) return { drawn: true, audio_url: null };
                const response = await fetch(url, { cache: 'no-store' });
                const body = await response.arrayBuffer();
                return {
                    drawn: true,
                    audio_url: url,
                    status: response.status,
                    content_type: response.headers.get('content-type'),
                    bytes: body.byteLength,
                };
            }""",
            [session, str(reply_id)],
        ),
    )


def _playable(on_screen: dict[str, object]) -> bool:
    content_type = on_screen.get("content_type")
    bytes_read = on_screen.get("bytes")
    return (
        on_screen.get("drawn") is True
        and isinstance(on_screen.get("audio_url"), str)
        and on_screen.get("status") == 200
        and isinstance(content_type, str)
        and content_type.startswith("audio/")
        and isinstance(bytes_read, int)
        and bytes_read > 0
    )


def test_my_return_is_shown_the_answer_my_hidden_page_owed(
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
            "this server never took the subscription a push would reach",
            {"endpoint": endpoint},
            pending={},
            explains={},
        )
    page.goto("about:blank")
    open_empty_conversation(page, server)
    session = current_session_id(page)
    peer_a = peer_id(page)

    start_offset = log.stat().st_size
    held: JsonRecord | None = None
    returned: JsonRecord | None = None
    mechanism = "never hidden"
    visibility: CDPSession | None = None
    turn = ""
    armed = drive_seam(
        server, _SEAM, "arm", session_id=session, deadline_s=_SEAM_DEADLINE_S
    )
    disarmed: dict[str, object] = {}
    landed: JsonRecord | None = None
    with ServerEventCursor(log) as cursor:
        try:
            turn = say_one_turn(page)
            wait_until_accepted(page, turn)
            try:
                held = cursor.wait_for(
                    _seam_record("held", peer_a, turn), timeout=_HELD_WITHIN_S
                ).record
            except TimeoutError:
                held = None
            if held is not None:
                visibility, mechanism = hide_page(page)
                show_page(page, visibility)
                visibility = None
                try:
                    returned = cursor.wait_for(
                        _a_return_committed(peer_a),
                        timeout=_RETURN_COMMITTED_WITHIN_S,
                    ).record
                except TimeoutError:
                    returned = None
        finally:
            if visibility is not None:
                show_page(page, visibility)
            disarmed = cleanup.release(_SEAM, session_id=session)
        if returned is not None and wait_for_stored_answers(
            server, session, 1, within_s=_ANSWERED_WITHIN_S
        ):
            try:
                landed = cursor.wait_for(
                    _event_naming("voice.answer_landed", turn),
                    timeout=_LANDED_WITHIN_S,
                ).record
            except TimeoutError:
                landed = None  # no landing decision is a red, judged below
        if landed is not None:
            try:
                cursor.wait_for(
                    _event_naming("voice.answer_push", turn),
                    timeout=_T_SHOW_S + _PUSH_LOGGED_WITHIN_S,
                )
            except TimeoutError:
                pass  # no push is what the page's ack owes: judged below
    end_offset = log.stat().st_size
    peer_b = None if returned is None else returned.get("pc_id")
    peer_now = peer_id(page)

    window = records(log, start_offset, end_offset)
    timeouts = _named(
        window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}
    )
    seam_events = [
        (r.get("outcome"), r.get("pc_id"), r.get("turn_id"))
        for r in _named(window, **{"event.name": "test_seam", "operation": _SEAM})
    ]
    cancels = [r for r in window if _seam_record("cancelled", peer_a, turn)(r)]
    committed = [r for r in window if _event_naming("voice.reply_committed", turn)(r)]
    commits = [r.get("pc_id") for r in committed]
    reply_ids = [
        reply for r in committed for reply in _ids(r.get("assistant_turn_ids"))
    ]
    decisions = [
        (r.get("outcome"), r.get("count"))
        for r in window
        if _event_naming("voice.answer_landed", turn)(r)
    ]
    acks = [
        r.get("outcome") for r in _named(window, **{"event.name": "voice.answer_shown"})
    ]
    pushes = [
        {k: r.get(k) for k in ("outcome", "count", "landing_id", "pc_id")}
        for r in window
        if _event_naming("voice.answer_push", turn)(r)
    ]
    answers = stored_answers(server, session)
    on_screen = _reply_on_screen(page, session, reply_ids[0] if reply_ids else None)
    measured: dict[str, object] = {
        "seam": seam_events,
        "cancels_of_a_hold": len(cancels),
        "reply_commits_for_u": commits,
        "stored_answers": answers,
        "landing_decisions": decisions,
        "acks": acks,
        "pushes": pushes,
        "reply_on_b": on_screen,
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "peer_a": peer_a,
        "peer_b": peer_b,
        "peer_now": peer_now,
        "turn_id": turn,
        "visibility": mechanism,
        "held": None if held is None else held.get("timestamp"),
        "returned": None if returned is None else returned.get("timestamp"),
        "landed": None if landed is None else landed.get("timestamp"),
        "arm": armed,
        "disarm": disarmed,
        "window_bytes": [start_offset, end_offset],
        "reddening": {
            "u_committed_once_by_a": f"anything but [{peer_a!r}], e.g. [{peer_b!r}]",
            "a_hold_never_cancelled": "a cancel of A's hold for U",
            "one_stored_answer": "0 or 2",
            "u_landing_shown_to_b": "anything but [('show', 1)]",
            "b_acked_shown": "anything but ['shown']",
            "no_push_for_u": "a voice.answer_push naming U",
            "reply_playable_on_b": "not drawn, no audio URL, or a failed audio fetch",
        },
    }
    print("[carrier6] " + json.dumps(measured | witness, default=str), flush=True)

    pending = {
        "u_committed_once_by_a": commits == [peer_a],
        "a_hold_never_cancelled": not cancels,
        "one_stored_answer": answers == 1,
        "u_landing_shown_to_b": decisions == [("show", 1)],
        "b_acked_shown": acks == ["shown"],
        "no_push_for_u": not pushes,
        "reply_playable_on_b": _playable(on_screen),
    }
    if timeouts:
        void_carrier(
            "a seam let go at its deadline",
            measured | witness | {"released": timeouts},
            pending=pending,
            explains=dict.fromkeys(
                pending, "the hold ended by timeout, not the carrier"
            ),
        )
    if held is None:
        void_carrier(
            "the seam never held A's answer for U: no answer was in flight",
            measured | witness,
            pending=pending,
            explains=dict.fromkeys(pending, "the window held no answer in flight"),
        )
    if returned is None:
        void_carrier(
            "the page's return was never committed on a new peer",
            measured | witness,
            pending=pending,
            explains=dict.fromkeys(pending, "the window held no return to show it to"),
        )
    for name, conjunct in pending.items():
        _gate({name: conjunct}, measured=measured, witness=witness)
        assert conjunct, f"{name} does not hold: {measured!r}"
    cleanup.judge()
