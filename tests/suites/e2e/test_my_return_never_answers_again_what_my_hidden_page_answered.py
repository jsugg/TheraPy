"""My return never answers again what my hidden page already answered (AC-7, R34).

The R34 follow-through carrier for the reconnect courtesy (Sol `4d7a1fa` #2). Page P
holds conversation S on peer A and says U, which A accepts durably and answers: the
`hold_before_canonical_commit` seam, armed for S, holds A's written reply just before
its canonical commit. P hides and comes back, so P offers S again on peer B, and B's
build reads S's history (U, and no answer to it) and is held by
`hold_before_reply_obligation` before it decides whether it owes U a reply. Then the
carrier lets A commit; `hold_after_canonical_commit` holds A's stored reply short of
its voice and its landing. Only then does B decide, and go live: U's durable intake
says the intake path answers U, under its claim, so B owes U nothing and never asks
the model (at `4d7a1fa` B read U's intake after A's commit, found it answered and so
owed, and answered U a second time through `add_turn`, 1.5 s after P was ready).
Last, the carrier lets A land its answer, which main shows P on B.

Real Chrome and real models on `lifecycle_fault_server` (H5).

**Preconditions (VOID, not RED).** Both workers quiescent first (H7). Each seam held
what it was armed for: A's reply before its commit, B's build (a peer other than A)
before its decision, then A's stored reply. P's return was committed on B. P received
B's history (`session` on its new channel). No seam let go at its deadline.

**Observation window (G-17).** From the `server.log` offset before U is said to the
offset once A's landing is decided and drawn on P; B's courtesy window spans
`_COURTESY_WINDOW_S` from P receiving B's history, which covers the courtesy's grace
(1.5 s) and its opening note's recall deadline (2 s), so a courtesy would have asked
the model within it.
- `u_committed_once_by_a`: the `pc_id`s of every `voice.reply_committed` naming U are
  exactly `[A]`. Reddening value: two, or `[]`.
- `b_owes_u_nothing`: B, held at its own decision (`held_b`), reports no reply obligation
  for U: the store owes nothing for a turn its voice intake answers. Reddening value:
  `[("decide", "owed")]`.
- `b_never_asked_the_model`: no `llm.attempt_started` with `pc_id` B in the window.
  Reddening value: one or more (the courtesy's call). Its positive witness is
  `a_asked_the_model`: at least one `llm.attempt_started` with `pc_id` A.
- `one_stored_answer`: the session stores exactly one assistant turn. Reddening value:
  2.
- `one_reply_on_p`: P draws exactly one assistant reply in S, A's committed one.
  Reddening value: two replies, or none, or another id.

**RED at `4d7a1fa`**: B answers U a second time.

**Single mutation:** the return takes its build-time history's last turn as owed
instead of the store's read -> B is owed U -> RED on `b_owes_u_nothing`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    SeamName,
    await_quiescence,
    drive_seam,
    peer_id,
    say_one_turn,
    stored_answers,
    void_carrier,
    wait_for_held,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_my_return_is_shown_the_answer_my_hidden_page_owed import (
    _a_return_committed,  # pyright: ignore[reportPrivateUsage]
    _event_naming,  # pyright: ignore[reportPrivateUsage]
    _ids,  # pyright: ignore[reportPrivateUsage]
    _named,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.server_events import JsonRecord, ServerEventCursor

if TYPE_CHECKING:
    from playwright.sync_api import CDPSession

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
_BEFORE_COMMIT: Final[SeamName] = "hold_before_canonical_commit"
_BEFORE_DECIDING: Final[SeamName] = "hold_before_reply_obligation"
_AFTER_COMMIT: Final[SeamName] = "hold_after_canonical_commit"
#: Under each seam's ceiling (H6), past every wait it spans.
_BEFORE_COMMIT_DEADLINE_S: Final = 240.0
#: Inside B's build, which main ends at its 12 s promotion budget.
_BEFORE_DECIDING_DEADLINE_S: Final = 8.0
_AFTER_COMMIT_DEADLINE_S: Final = 110.0
#: A real decode and the capped model's answer, on a shared box: the hold is reached.
_HELD_WITHIN_S: Final = 150.0
#: The page's return offered, connected and built as far as its decision.
_RETURN_HELD_WITHIN_S: Final = 30.0
#: Once let go, A stores the reply it has already written.
_STORED_WITHIN_S: Final = 6.0
#: B's rest of its build, and its commit.
_RETURN_COMMITTED_WITHIN_S: Final = 30.0
#: B's history on P's new channel, once B committed.
_HISTORY_WITHIN_S: Final = 15.0
#: The courtesy's grace (1.5 s) and its opening note's recall deadline (2 s), spelled
#: here, with the room a loaded box takes to start a model call.
_COURTESY_WINDOW_S: Final = 20.0
#: A courtesy's call, once started, is a whole reply on the capped model.
_COURTESY_STORED_WITHIN_S: Final = 120.0
#: Once let go, A voices and lands its answer, and main decides it.
_LANDED_WITHIN_S: Final = 120.0
#: P reads the conversation it was shown and draws the reply.
_DRAWN_WITHIN_S: Final = 10.0
_AC: Final = "AC-7-r34-courtesy"
_gate = partial(
    print_gate_assertion,
    _AC,
    "my-return-never-answers-again-what-my-hidden-page-answered",
    start="server.log offset just before U is said",
    end="A's landing for U decided and drawn on P, or a wait's bound ran out",
)


def _asked_the_model(pc_id: object) -> Callable[[JsonRecord], bool]:
    def matches(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "llm.attempt_started"
            and record.get("pc_id") == pc_id
        )

    return matches


def _histories_received(page: Page, session: str) -> int:
    """How many times P was sent S's history (`session`) on any of its channels."""
    return cast(
        "int",
        page.evaluate(
            """(sessionId) => (window.__voiceReceived || []).filter(
                (message) => message && message.type === "session"
                    && message.session_id === sessionId
            ).length""",
            session,
        ),
    )


def _replies_on_p(page: Page, session: str) -> list[str]:
    """Every assistant reply P draws in S, by stored id."""
    return cast(
        "list[str]",
        page.evaluate(
            """(sessionId) => [...document.querySelectorAll('.msg.assistant')]
                .filter((m) => m.dataset.sessionId === sessionId)
                .map((m) => m.dataset.turnId || '')""",
            session,
        ),
    )


def _wait(condition: Callable[[], bool], within_s: float) -> bool:
    """Whether `condition` held within `within_s`, read every 50 ms."""
    deadline = time.monotonic() + within_s
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def test_my_return_never_answers_again_what_my_hidden_page_answered(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)

    page = lifecycle_fault_pages()
    page.goto("about:blank")
    open_empty_conversation(page, server)
    session = current_session_id(page)
    peer_a = peer_id(page)

    start_offset = log.stat().st_size
    turn = ""
    mechanism = "never hidden"
    visibility: CDPSession | None = None
    held_a: JsonRecord | None = None
    held_b: JsonRecord | None = None
    stored_a: JsonRecord | None = None
    returned: JsonRecord | None = None
    history = False
    courtesy: JsonRecord | None = None
    landed: JsonRecord | None = None
    histories = 0
    arms: dict[str, object] = {}
    releases: dict[str, object] = {}

    def arm(seam: SeamName, deadline_s: float) -> None:
        arms[seam] = drive_seam(
            server, seam, "arm", session_id=session, deadline_s=deadline_s
        )

    def release(seam: SeamName, *, cleaning_up: bool = False) -> None:
        if seam in arms and seam not in releases:
            releases[seam] = (
                cleanup.release(seam, session_id=session)
                if cleaning_up
                else drive_seam(server, seam, "release", session_id=session)
            )

    with ServerEventCursor(log) as cursor:
        try:
            arm(_BEFORE_COMMIT, _BEFORE_COMMIT_DEADLINE_S)
            turn = say_one_turn(page)
            wait_until_accepted(page, turn)
            held_a = wait_for_held(
                log,
                start_offset,
                _BEFORE_COMMIT,
                within_s=_HELD_WITHIN_S,
                pc_id=peer_a,
                turn_id=turn,
            )
            if held_a is not None:
                arm(_BEFORE_DECIDING, _BEFORE_DECIDING_DEADLINE_S)
                histories = _histories_received(page, session)
                visibility, mechanism = hide_page(page)
                show_page(page, visibility)
                visibility = None
                held_b = wait_for_held(
                    log,
                    start_offset,
                    _BEFORE_DECIDING,
                    within_s=_RETURN_HELD_WITHIN_S,
                    turn_id=turn,
                )
            if held_b is not None and held_b.get("pc_id") != peer_a:
                arm(_AFTER_COMMIT, _AFTER_COMMIT_DEADLINE_S)
                release(_BEFORE_COMMIT)
                stored_a = wait_for_held(
                    log,
                    start_offset,
                    _AFTER_COMMIT,
                    within_s=_STORED_WITHIN_S,
                    pc_id=peer_a,
                    turn_id=turn,
                )
                release(_BEFORE_DECIDING)
            if stored_a is not None:
                try:
                    returned = cursor.wait_for(
                        _a_return_committed(peer_a),
                        timeout=_RETURN_COMMITTED_WITHIN_S,
                    ).record
                except TimeoutError:
                    returned = None
            if returned is not None:
                history = _wait(
                    lambda: _histories_received(page, session) > histories,
                    _HISTORY_WITHIN_S,
                )
            if history and returned is not None:
                try:
                    courtesy = cursor.wait_for(
                        _asked_the_model(returned.get("pc_id")),
                        timeout=_COURTESY_WINDOW_S,
                    ).record
                except TimeoutError:
                    courtesy = None  # no courtesy is what U's intake owes: judged below
                if courtesy is not None:
                    # Settled before the count is read, so a red reads whole.
                    wait_for_stored_answers(
                        server, session, 2, within_s=_COURTESY_STORED_WITHIN_S
                    )
        finally:
            if visibility is not None:
                show_page(page, visibility)
            for seam in (_BEFORE_DECIDING, _BEFORE_COMMIT, _AFTER_COMMIT):
                release(seam, cleaning_up=True)
        if returned is not None:
            try:
                landed = cursor.wait_for(
                    _event_naming("voice.answer_landed", turn),
                    timeout=_LANDED_WITHIN_S,
                ).record
            except TimeoutError:
                landed = None  # no landing decision is a red on P's screen, below
    peer_b = None if returned is None else returned.get("pc_id")
    committed_ids = [
        reply
        for r in records(log, start_offset, log.stat().st_size)
        if _event_naming("voice.reply_committed", turn)(r)
        for reply in _ids(r.get("assistant_turn_ids"))
    ]
    if landed is not None and committed_ids:
        reply_id = str(committed_ids[0])
        _wait(lambda: reply_id in _replies_on_p(page, session), _DRAWN_WITHIN_S)
    end_offset = log.stat().st_size

    window = records(log, start_offset, end_offset)
    timeouts = _named(
        window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}
    )
    seams = [
        (r.get("operation"), r.get("outcome"), r.get("pc_id"))
        for r in _named(window, **{"event.name": "test_seam"})
    ]
    commits = [
        r.get("pc_id")
        for r in window
        if _event_naming("voice.reply_committed", turn)(r)
    ]
    decisions = [
        (r.get("operation"), r.get("outcome"))
        for r in window
        if r.get("event.name") == "voice.reply_obligation"
        and r.get("turn_id") == turn
        and r.get("pc_id") == peer_b
    ]
    b_asked = [r for r in window if peer_b is not None and _asked_the_model(peer_b)(r)]
    a_asked = [r for r in window if _asked_the_model(peer_a)(r)]
    answers = stored_answers(server, session)
    on_p = _replies_on_p(page, session)
    measured: dict[str, object] = {
        "seams": seams,
        "reply_commits_for_u": commits,
        "committed_ids": committed_ids,
        "b_decisions": decisions,
        "b_model_calls": len(b_asked),
        "a_model_calls": len(a_asked),
        "stored_answers": answers,
        "replies_on_p": on_p,
    }
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "peer_a": peer_a,
        "peer_b": peer_b,
        "turn_id": turn,
        "visibility": mechanism,
        "held_a": None if held_a is None else held_a.get("timestamp"),
        "held_b": None if held_b is None else held_b.get("pc_id"),
        "stored_a": None if stored_a is None else stored_a.get("timestamp"),
        "returned": None if returned is None else returned.get("timestamp"),
        "history_on_p": history,
        "courtesy_call": None if courtesy is None else courtesy.get("timestamp"),
        "landed": None if landed is None else landed.get("timestamp"),
        "arms": arms,
        "releases": releases,
        "window_bytes": [start_offset, end_offset],
        "reddening": {
            "u_committed_once_by_a": f"anything but [{peer_a!r}]",
            "b_owes_u_nothing": "[('decide', 'owed')]",
            "b_never_asked_the_model": "one or more llm.attempt_started for B",
            "a_asked_the_model": "none for A: the capture is blind",
            "one_stored_answer": "2",
            "one_reply_on_p": "anything but [A's committed id]",
        },
    }
    print(
        "[return-courtesy] " + json.dumps(measured | witness, default=str), flush=True
    )

    pending = {
        "u_committed_once_by_a": commits == [peer_a],
        "b_owes_u_nothing": decisions == [],
        "a_asked_the_model": bool(a_asked),
        "b_never_asked_the_model": not b_asked,
        "one_stored_answer": answers == 1,
        "one_reply_on_p": bool(committed_ids) and on_p == [str(committed_ids[0])],
    }
    _void_unless_the_window_held(
        measured | witness,
        pending,
        timeouts=timeouts,
        held_a=held_a,
        held_b=held_b,
        peer_a=peer_a,
        stored_a=stored_a,
        returned=returned,
        history=history,
    )
    for name, conjunct in pending.items():
        _gate({name: conjunct}, measured=measured, witness=witness)
        assert conjunct, f"{name} does not hold: {measured!r}"
    cleanup.judge()


def _void_unless_the_window_held(
    evidence: dict[str, object],
    pending: dict[str, bool],
    *,
    timeouts: list[dict[str, Any]],
    held_a: JsonRecord | None,
    held_b: JsonRecord | None,
    peer_a: str,
    stored_a: JsonRecord | None,
    returned: JsonRecord | None,
    history: bool,
) -> None:
    """VOID, with every conjunct explained, when the race was never staged."""
    reasons = (
        (bool(timeouts), "a seam let go at its deadline"),
        (held_a is None, "the seam never held A's reply for U before its commit"),
        (
            held_b is None or held_b.get("pc_id") == peer_a,
            "no return's build was held before its decision about U",
        ),
        (stored_a is None, "A's stored reply was never held short of its landing"),
        (returned is None, "the page's return was never committed on a new peer"),
        (not history, "the page never received the return's history"),
    )
    for missing, reason in reasons:
        if missing:
            void_carrier(
                reason,
                evidence | {"released": timeouts},
                pending=pending,
                explains=dict.fromkeys(pending, f"the window never held it: {reason}"),
            )
