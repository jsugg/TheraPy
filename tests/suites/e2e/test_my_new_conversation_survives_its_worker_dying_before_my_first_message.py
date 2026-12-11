"""My new conversation survives its worker dying before my first message is stored.

C3 Part 4b (AC-3 "in the correct conversation", spec:544; AC-5, AC-7, AC-10). A
conversation with no stored turn is known only to main, by the id my page holds. I
record U, my first message in it, and the worker hosting it is killed (SIGKILL through
the container) with U whole in its pipeline and not yet stored (`hold_before_voice_intake`,
its `held` naming U, A, the process's incarnation and pid). My page notices the death,
reconnects naming A, and resends U from its outbox: the reconnect must resume A, and
U be stored and answered there, live.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). A had no stored turn before
U (the app reads it as absent). The barrier was reached for U in A, by a worker; the
seam was never `released_by_timeout`, nor let go by the dying process before its kill;
the page reconnected (an offer after the kill).

**Observation window (G-17).** From the kill to A's stored answer inside the derived guard;
U's bubble sampled from its first pending render (an in-page MutationObserver).
- `the_reconnect_resumes_a`: the page's conversation after the reconnect is A, and
  the reconnect's offer named A. Reddening value: another id (a fresh conversation,
  as at `fe26980`, where A outlived main's 5 s grace by nothing).
- `one_message_and_one_answer_in_a`: A holds U's one intake, one user turn and one
  answer; no other conversation the page opened holds U. Reddening value: none in A
  (U stored into a conversation nobody hosts and left unanswered), or two.
- `the_deadline_holds`: no sample 30 s or more after U's first pending render shows a
  placeholder. Reddening value: any such sample.

Measured, not gated: the kill to the page's reconnect offer, the figure the recovery
window is derived from (`dispatcher._DEATH_RESUME_WINDOW_S`).

**RED at `fe26980`:** the reconnect, ~11 s after the kill, finds neither a row nor
main's record of A and opens a fresh conversation; U's resend stores A, which nobody
hosts. **Mutation (G-14):** a death-ended conversation keeps the 5 s grace -> RED.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Final, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    peer_id,
    say_one_turn,
    void_carrier,
    wait_for_held,
    wait_for_stored_answers,
)
from tests.suites.e2e.test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds import (
    _VOICE_STATES_JS,  # pyright: ignore[reportPrivateUsage]
    _states,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_recording_survives_a_worker_killed_around_its_durable_ack import (
    _answers,  # pyright: ignore[reportPrivateUsage]
    _intakes_of,  # pyright: ignore[reportPrivateUsage]
    _session,  # pyright: ignore[reportPrivateUsage]
    _user_turns_of,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    current_session_id,
    open_empty_conversation,
    wait_for,
)
from tests.utils.gate_marker import print_gate_assertion

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
_HELD_WITHIN_S: Final = 60.0
_SEAM_DEADLINE_S: Final = 30.0
#: The page notices its peer died and reconnects, as the worker-kill carrier allows.
_RECOVERS_WITHIN_MS: Final = 90_000
#: A real decode and the capped model's answer, on a shared box.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: AC-5's bound, from U's first pending render.
_PENDING_BOUND_MS: Final = 30_000
_AC: Final = "C3-part4b"
_CLAIM: Final = "my-new-conversation-survives-its-worker-dying-before-my-first-message"


def _offered_session(url: str) -> str | None:
    named = parse_qs(urlsplit(url).query).get("session", [])
    return named[0] if named else None


def _open_session(page: Page) -> str | None:
    value = page.evaluate(
        """() => (0, eval)("typeof openSessionId === 'string' ? openSessionId : null")"""
    )
    return value if isinstance(value, str) else None


def test_my_new_conversation_survives_its_worker_dying_before_my_first_message(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)
    gate = partial(print_gate_assertion, _AC, _CLAIM)

    page = lifecycle_fault_pages()
    offers = OfferLog.watch(page)
    page.add_init_script(_VOICE_STATES_JS)
    open_empty_conversation(page, server)
    session_a = current_session_id(page)
    unstored = _session(server, session_a)
    if _rows_of(unstored):
        void_carrier(
            "conversation A was stored before its first message",
            {"session_a": session_a, "stored": unstored},
            pending={},
            explains={},
        )
    start_offset = log.stat().st_size
    witness: dict[str, object] = {"server": server, "session_a": session_a}
    drive_seam(
        server,
        "hold_before_voice_intake",
        "arm",
        session_id=session_a,
        deadline_s=_SEAM_DEADLINE_S,
    )
    try:
        turn = say_one_turn(page)
        witness["turn"] = turn
        held = wait_for_held(
            log,
            start_offset,
            "hold_before_voice_intake",
            within_s=_HELD_WITHIN_S,
            turn_id=turn,
            session_id=session_a,
        )
        if held is None or not held.get("incarnation"):
            void_carrier(
                "U never reached its boundary in a worker",
                {"held": held} | witness,
                pending={},
                explains={},
            )
        victim = _warm_record(log, held["service.instance.id"])
        if victim.get("pid") != held.get("pid"):
            void_carrier(
                "the barrier named another process than the worker's",
                {"held": held, "victim": dict(victim)},
                pending={},
                explains={},
            )
        offers_before = len(offers.urls)
        peer_before = peer_id(page)
        killed_at = time.monotonic()
        _kill(cast(int, victim["pid"]))
    finally:
        cleanup.release("hold_before_voice_intake", session_id=session_a)
    witness["victim"] = {k: victim.get(k) for k in ("index", "pid")}
    wait_for(
        page,
        """(before) => (0, eval)(
          "typeof peerConnectionId === 'string' ? peerConnectionId : null"
        ) !== before
          && document.querySelector('#status')?.textContent === 'listening'""",
        peer_before,
        "the page never reconnected after its worker died",
        timeout_ms=_RECOVERS_WITHIN_MS,
    )
    reconnect_ms = (time.monotonic() - killed_at) * 1000
    reconnected_to = _open_session(page)
    answered = wait_for_stored_answers(
        server, session_a, 1, within_s=_ANSWERED_WITHIN_S
    )
    end_offset = log.stat().st_size

    window = records(log, start_offset, end_offset)
    if any(
        record.get("event.name") == "test_seam"
        and record.get("outcome") == "released_by_timeout"
        for record in window
    ):
        void_carrier(
            "a seam let go at its deadline",
            {"window": window[-40:]},
            pending={},
            explains={},
        )
    if let_go_before_its_death(window, held):
        void_carrier(
            "the barrier let go before the kill, so the kill was past its boundary",
            {"let_go": let_go_before_its_death(window, held)},
            pending={},
            explains={},
        )
    reconnects = offers.urls[offers_before:]
    if not reconnects:
        void_carrier(
            "the page never offered again after the kill",
            {"offers": offers.urls} | witness,
            pending={},
            explains={},
        )
    stored_a = _session(server, session_a)
    elsewhere = (
        None
        if reconnected_to is None or reconnected_to == session_a
        else _session(server, reconnected_to)
    )
    states = _states(page)
    first_render = next((s["at"] for s in states if s["placeholder"]), None)
    late = (
        []
        if first_render is None
        else [
            {k: s[k] for k in ("at", "placeholder", "retryable", "texts")}
            for s in states
            if s["at"] >= first_render + _PENDING_BOUND_MS and s["placeholder"]
        ]
    )
    measured: dict[str, object] = {
        "kill_to_listening_again_ms": round(reconnect_ms),
        "reconnect_offers_named": [_offered_session(url) for url in reconnects],
        "reconnected_to": reconnected_to,
        "answered": answered,
        "a": {
            "intakes": _intakes_of(stored_a, turn),
            "user_turns": _user_turns_of(stored_a, turn),
            "answers": _answers(stored_a),
        },
        "elsewhere": None
        if elsewhere is None
        else {
            "intakes": _intakes_of(elsewhere, turn),
            "user_turns": _user_turns_of(elsewhere, turn),
        },
        "first_render_ms": first_render,
        "placeholders_past_30_s": late,
    }
    print("[c3-part4b] " + json.dumps(measured | witness, default=str))
    window_gate = partial(
        gate,
        start="the SIGKILL of the worker holding U",
        end=f"A's stored answer to U (<= {_ANSWERED_WITHIN_S:g} s)",
        measured=measured,
        witness=witness,
    )

    resumed = reconnected_to == session_a and all(
        _offered_session(url) == session_a for url in reconnects
    )
    window_gate({"the_reconnect_resumes_a": resumed})
    assert resumed, f"the reconnect did not resume A: {measured!r}"
    once_in_a = (
        answered
        and measured["a"] == {"intakes": 1, "user_turns": 1, "answers": 1}
        and (
            elsewhere is None
            or measured["elsewhere"] == {"intakes": 0, "user_turns": 0}
        )
    )
    window_gate({"one_message_and_one_answer_in_a": once_in_a})
    assert once_in_a, f"U was not stored and answered once, in A: {measured!r}"
    holds = first_render is not None and not late
    window_gate({"the_deadline_holds": holds})
    assert holds, f"U was still pending 30 s after it was first shown: {measured!r}"
    cleanup.judge()


def _rows_of(payload: Mapping[str, object]) -> list[Any]:
    turns = payload.get("turns")
    intakes = payload.get("voice_intakes")
    return [
        *(cast("list[Any]", turns) if isinstance(turns, list) else []),
        *(cast("list[Any]", intakes) if isinstance(intakes, list) else []),
    ]
