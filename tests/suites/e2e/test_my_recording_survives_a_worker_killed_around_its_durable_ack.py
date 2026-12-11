"""My recording survives its worker being killed on either side of its durable ACK.

C3 Part 2 (AC-7, AC-10; durable acceptance, spec 2026-10-11; route by ownership,
2026-10-14). I record U in conversation A, and the worker hosting A is killed
(SIGKILL through the container) at one side of U's durable acceptance, acknowledged
by the barrier holding U there (`test_seam held`, naming U, A, the process's
incarnation and pid):

- `before_acceptance`: U has reached A's pipeline whole and is not yet stored
  (`hold_before_voice_intake`). My page still holds U and resends it once A is back.
  A is a stored conversation already (one answered turn): nothing of U stores it,
  and a conversation never stored is resumable only within main's 5 s grace, which a
  worker's death outlasts (reported separately; not this carrier's claim).
- `after_commit_before_ack`: U is stored and its ACK has not left
  (`hold_before_intake_ack`). My page resends U or receives its durable receipt
  in A's history.
- `after_commit_before_ack_replayed_over_b`: as the last, but I start a new
  conversation B before returning to A. U stays A's regardless of the connection
  and A answers it once I return.

A recording the server has not acknowledged is in flight or retained, never lost
(AC-10); the server's acknowledgement means it is stored (durable acceptance); and
however it gets there, U is one intake and one answer, in A (AC-7, spec:424).

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). The barrier was reached,
for U in A, by a worker; the seam was never `released_by_timeout`, nor let go by the dying process before its kill.

**Observation windows (G-17).**
- *The boundary*: the moment the barrier holds U, before the kill.
  - `no_ack_before_commit`: the page has received no `audio_turn_ack accepted` for
    U, and A's stored intakes hold U exactly when the case says it is committed.
    Reddening value: an ACK for U already on the page (as when the ACK leaves before
    the store), or the store disagreeing with the boundary.
  - `retained_through_the_kill`: U is still in the page's outbox after the kill.
- *The recovery*: from listening on return to A to its stored answer to U (<= 240 s).
  - `same_recording_recovered`: every send of U has the same SHA-256 and sample
    count. With one send, the committed cases require U's receipt in A's
    post-kill history and the same audio identity in A's durable store.
  - `one_intake_in_a`: A's intakes hold U once; B's none.
  - `one_answer_in_a`: A holds one user turn for U and one answer more than before
    U; B neither.

**RED (G-14).** Inherited (C2 durable acceptance, route by ownership): the boundary
proof is what is missing, not the behaviour. Mutation: the durable ACK leaves before
U reaches the store -> `no_ack_before_commit` RED.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    SeamName,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    observe_stored_answers,
    say_one_turn,
    void_carrier,
    wait_for_held,
    wait_for_stored_answers,
    wait_until_accepted,
)
from tests.suites.e2e.test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds import (
    _RETURN_HISTORY_JS,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    CONNECT_CEILING_MS,
    current_session_id,
    open_empty_conversation,
    received,
    sent,
    wait_for,
)
from tests.utils import container_files
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.type_contracts import PointerDispatcher
from therapy.database import database_path

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: U spoken and released, carried whole to A's pipeline.
_HELD_WITHIN_S: Final = 60.0
_SEAM_DEADLINE_S: Final = 30.0
#: The page notices its peer died and reconnects A, as the worker-kill carrier allows.
_RECOVERS_WITHIN_MS: Final = 90_000
#: A real decode and the capped model's answer, on a shared box.
_ANSWERED_WITHIN_S: Final = 240.0
_REQUEST_TIMEOUT_S: Final = 10.0
_AC: Final = "C3-part2"
_CLAIM: Final = "my-recording-survives-a-worker-killed-around-its-durable-ack"


@dataclass(frozen=True, slots=True)
class _Case:
    seam: SeamName
    #: U is in A's store at the boundary.
    committed: bool
    #: Visit a new conversation B before returning to A.
    over_b: bool

    @property
    def stored_first(self) -> bool:
        """A must be a stored conversation before U: U's own commit does not store it
        here, and only a stored one is resumable past main's 5 s grace (finding)."""
        return not self.committed


_CASES: Final[dict[str, _Case]] = {
    "before_acceptance": _Case(
        "hold_before_voice_intake", committed=False, over_b=False
    ),
    "after_commit_before_ack": _Case(
        "hold_before_intake_ack", committed=True, over_b=False
    ),
    "after_commit_before_ack_replayed_over_b": _Case(
        "hold_before_intake_ack", committed=True, over_b=True
    ),
}


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _session(server: str, session_id: str) -> Mapping[str, object]:
    """A conversation as the app reads it; an unstored one has no turns and intakes."""
    try:
        with urllib.request.urlopen(  # noqa: S310
            f"{server}/api/sessions/{session_id}", timeout=_REQUEST_TIMEOUT_S
        ) as response:
            payload: object = json.loads(response.read())
    except urllib.error.HTTPError as missing:
        if missing.code == 404:
            return {"turns": [], "voice_intakes": []}
        raise
    assert isinstance(payload, dict), f"invalid session payload: {payload!r}"
    return cast("Mapping[str, object]", payload)


def _rows(payload: Mapping[str, object], key: str) -> list[Mapping[str, object]]:
    rows = payload.get(key)
    return cast("list[Mapping[str, object]]", rows if isinstance(rows, list) else [])


def _intakes_of(payload: Mapping[str, object], turn_id: str) -> int:
    return sum(row.get("turn_id") == turn_id for row in _rows(payload, "voice_intakes"))


def _user_turns_of(payload: Mapping[str, object], turn_id: str) -> int:
    return sum(
        row.get("role") == "user" and row.get("client_turn_id") == turn_id
        for row in _rows(payload, "turns")
    )


def _answers(payload: Mapping[str, object]) -> int:
    return sum(row.get("role") == "assistant" for row in _rows(payload, "turns"))


def _acked(page: Page, turn_id: str) -> bool:
    return any(
        message.get("type") == "audio_turn_ack"
        and message.get("status") == "accepted"
        and message.get("turn_id") == turn_id
        for message in received(page)
    )


def _sends_of(page: Page, turn_id: str) -> list[dict[str, object]]:
    """Each time U went on a wire: from a `begin` to its `end`, the PCM it carried."""
    sends: list[dict[str, object]] = []
    pcm: bytearray | None = None
    session: object = None
    for message in sent(page):
        if message.get("type") != "audio_turn" or message.get("turn_id") != turn_id:
            continue
        phase = message.get("phase")
        if phase == "begin":
            pcm, session = bytearray(), message.get("session_id")
        elif phase == "chunk" and pcm is not None:
            pcm.extend(base64.b64decode(cast(str, message.get("pcm", ""))))
        elif phase == "end" and pcm is not None:
            sends.append(
                {
                    "session_id": session,
                    "sha256": hashlib.sha256(pcm).hexdigest(),
                    "samples": len(pcm) // 2,
                }
            )
            pcm = None
    return sends


_RETURNED_TO_A_JS: Final = """({session, killAt}) => window.__returnHistory.some((entry) =>
    entry.session_id === session && performance.timeOrigin + entry.__observedAt > killAt
)"""


def _history(page: Page) -> list[Mapping[str, object]]:
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("""() => [
            ...window.__returnHistory,
            ...(window.__voiceReceived || []).filter((m) => m.type === "session"),
        ].map((m) => ({...m, __observedAt: performance.timeOrigin + m.__observedAt}))"""),
    )


def _stored_audio(log: Path, session: str, turn: str) -> list[tuple[object, ...]]:
    return container_files.sqlite_rows(
        database_path(log.parent),
        "SELECT sha256, sample_count FROM voice_intake "
        f"WHERE session_id = CAST(X'{session.encode().hex()}' AS TEXT) "
        f"AND client_turn_id = CAST(X'{turn.encode().hex()}' AS TEXT)",
        container_only=True,
    )


def _recording_recovered(
    sends: Sequence[Mapping[str, object]],
    history: Sequence[Mapping[str, object]],
    stored_audio: list[tuple[object, ...]],
    *,
    session: str,
    turn: str,
    after_ms: float,
    committed: bool,
) -> bool:
    if not sends or not sends[0]["samples"]:
        return False
    original = (sends[0]["sha256"], sends[0]["samples"])
    if any((send["sha256"], send["samples"]) != original for send in sends):
        return False
    if len(sends) >= 2:
        return True
    if not committed or stored_audio != [original]:
        return False
    for snapshot in history:
        observed_at = snapshot.get("__observedAt")
        if (
            snapshot.get("type") in ("offer", "session_detail", "session")
            and snapshot.get("session_id") == session
            and isinstance(observed_at, int | float)
            and observed_at > after_ms
            and any(
                row.get("session_id") == session and row.get("turn_id") == turn
                for row in _rows(snapshot, "voice_intakes")
            )
        ):
            return True
    return False


def _in_outbox(page: Page, turn_id: str) -> bool:
    return bool(
        page.evaluate(
            """(turnId) => (0, eval)("audioTurnOutbox").has(turnId)""", turn_id
        )
    )


def _back_in(page: Page, server: str, session_id: str) -> None:
    """Open A again from the store, as a tapped notification does, and connect."""
    page.goto(f"{server}/#session/{session_id}")
    wait_for(
        page,
        """(sessionId) => (0, eval)(
          "typeof openSessionId === 'string' ? openSessionId : null"
        ) === sessionId""",
        session_id,
        f"the page never opened conversation {session_id!r} again",
        timeout_ms=CONNECT_CEILING_MS,
    )
    cast("PointerDispatcher", page.locator("#connect")).dispatch_event("click", {})


@pytest.mark.parametrize("case", list(_CASES))
def test_my_recording_survives_a_worker_killed_around_its_durable_ack(
    case: str,
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    spec = _CASES[case]
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)
    gate = partial(print_gate_assertion, _AC, f"{_CLAIM}:{case}")

    page = lifecycle_fault_pages()
    page.add_init_script(_RETURN_HISTORY_JS)
    open_empty_conversation(page, server)
    session_a = current_session_id(page)
    if spec.stored_first:
        opening = say_one_turn(page)
        wait_until_accepted(page, opening)
        assert wait_for_stored_answers(
            server, session_a, 1, within_s=_ANSWERED_WITHIN_S
        ), f"conversation A {session_a!r} never stored its first answer"
    answers_before = _answers(_session(server, session_a))
    start_offset = log.stat().st_size
    drive_seam(
        server, spec.seam, "arm", session_id=session_a, deadline_s=_SEAM_DEADLINE_S
    )
    witness: dict[str, object] = {
        "server": server,
        "session_a": session_a,
        "answers_before_u": answers_before,
    }
    try:
        turn = say_one_turn(page)
        witness["turn"] = turn
        held = wait_for_held(
            log,
            start_offset,
            spec.seam,
            within_s=_HELD_WITHIN_S,
            turn_id=turn,
            session_id=session_a,
        )
        if held is None or not held.get("incarnation"):
            void_carrier(
                f"{case}: U never reached its boundary in a worker",
                {"held": held} | witness,
                pending={},
                explains={},
            )
        victim = _warm_record(log, held["service.instance.id"])
        if victim.get("pid") != held.get("pid"):
            void_carrier(
                f"{case}: the barrier named another process than the worker's",
                {"held": held, "victim": dict(victim)},
                pending={},
                explains={},
            )
        at_boundary = {
            "acked": _acked(page, turn),
            "intakes_in_a": _intakes_of(_session(server, session_a), turn),
        }
        kill_at = cast(
            float, page.evaluate("() => performance.timeOrigin + performance.now()")
        )
        _kill(cast(int, victim["pid"]))
    finally:
        cleanup.release(spec.seam, session_id=session_a)
    retained = _in_outbox(page, turn)
    witness.update(held=held, victim={k: victim.get(k) for k in ("index", "pid")})

    session_b: str | None = None
    sends_before_return: list[dict[str, object]] = []
    history_before_return: list[Mapping[str, object]] = []
    if spec.over_b:
        page.locator("#session-new").click()
        wait_for(
            page,
            """(sessionA) => {
              const open = (0, eval)(
                "typeof openSessionId === 'string' ? openSessionId : null"
              );
              return typeof open === "string" && open !== sessionA;
            }""",
            session_a,
            "the new conversation B was never opened",
            timeout_ms=_RECOVERS_WITHIN_MS,
        )
        session_b = current_session_id(page)
        witness["session_b"] = session_b
        if page.evaluate("() => window.__v62CaptureProbe?.workers > 0"):
            expect(page.locator("#status")).to_have_text(
                "listening", timeout=_RECOVERS_WITHIN_MS
            )
        else:
            wait_for(
                page,
                """(turnId) => (window.__voiceReceived || []).some((message) =>
                  message.type === "audio_turn_ack" && message.status === "accepted"
                  && message.turn_id === turnId)""",
                turn,
                "U, resent over B, was never acknowledged",
                timeout_ms=_RECOVERS_WITHIN_MS,
            )
        sends_before_return = _sends_of(page, turn)
        history_before_return = _history(page)
        document_before_return = page.evaluate("() => performance.timeOrigin")
        _back_in(page, server, session_a)
        if page.evaluate("() => performance.timeOrigin") == document_before_return:
            # The same document still holds what was already read.
            sends_before_return, history_before_return = [], []
        expect(page.locator("#status")).to_have_text(
            "listening", timeout=_RECOVERS_WITHIN_MS
        )
        return_observed = "the returning page listening in A"
    else:
        wait_for(
            page,
            _RETURNED_TO_A_JS,
            {"session": session_a, "killAt": kill_at},
            "the page never read conversation A after the kill",
            timeout_ms=_RECOVERS_WITHIN_MS,
        )
        return_observed = "the page read A after the kill"
    answer_window_started = time.monotonic()
    delivery = observe_stored_answers(
        server, session_a, answers_before + 1,
        deadline=answer_window_started + _ANSWERED_WITHIN_S,
    )
    answer_window_ended = time.monotonic()
    answered = delivery.answered_at is not None
    end_offset = log.stat().st_size

    window = records(log, start_offset, end_offset)
    gate(
        {"status_reads_responsive": delivery.timeouts == 0, "answer_observed_before_cutoff": answered},
        start=return_observed, end=f"delivery or {_ANSWERED_WITHIN_S:g} s after return",
        measured={"start_monotonic": answer_window_started, "end_monotonic": answer_window_ended,
                  "answered_monotonic": delivery.answered_at, "read_timeouts": delivery.timeouts},
        witness=witness,
    )
    if _named(window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}):
        void_carrier(
            f"{case}: a seam let go at its deadline",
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
    stored_a = _session(server, session_a)
    stored_b: Mapping[str, object] | None = (
        None if session_b is None else _session(server, session_b)
    )
    sends = sends_before_return + _sends_of(page, turn)
    history = history_before_return + _history(page)
    stored_audio = (
        _stored_audio(log, session_a, turn)
        if spec.committed and len(sends) == 1
        else []
    )
    measured: dict[str, object] = {
        "at_boundary": at_boundary,
        "retained_after_kill": retained,
        "sends": sends,
        "stored_audio": stored_audio,
        "answered": answered,
        "intakes": {
            "a": _intakes_of(stored_a, turn),
            "b": None if stored_b is None else _intakes_of(stored_b, turn),
        },
        "user_turns": {
            "a": _user_turns_of(stored_a, turn),
            "b": None if stored_b is None else _user_turns_of(stored_b, turn),
        },
        "answers": {
            "a": _answers(stored_a),
            "b": None if stored_b is None else _answers(stored_b),
        },
    }
    print(f"[c3-part2:{case}] " + json.dumps(measured | witness, default=str))

    boundary_gate = partial(
        gate,
        start="the barrier's held record for U",
        end="the SIGKILL of the worker holding it",
        measured=measured,
        witness=witness,
    )
    no_early_ack = not at_boundary["acked"] and at_boundary["intakes_in_a"] == (
        1 if spec.committed else 0
    )
    boundary_gate({"no_ack_before_commit": no_early_ack})
    assert no_early_ack, f"U was acknowledged before it was stored: {measured!r}"
    boundary_gate({"retained_through_the_kill": retained})
    assert retained, f"my page let go of U before the server had it: {measured!r}"

    recovery_gate = partial(
        gate,
        start=return_observed,
        end="A's stored answer to U (<= 240 s)",
        measured=measured,
        witness=witness,
    )
    same = _recording_recovered(
        sends,
        history,
        stored_audio,
        session=session_a,
        turn=turn,
        after_ms=kill_at,
        committed=spec.committed,
    )
    recovery_gate({"same_recording_recovered": same})
    assert same, (
        f"U has neither an unchanged resend nor a matching receipt: {measured!r}"
    )
    every_send_names_a = all(s["session_id"] == session_a for s in sends)
    one_intake = _intakes_of(stored_a, turn) == 1 and (
        stored_b is None or _intakes_of(stored_b, turn) == 0
    )
    recovery_gate(
        {"one_intake_in_a": one_intake, "every_send_names_a": every_send_names_a}
    )
    assert every_send_names_a, f"a send of U named another conversation: {sends!r}"
    assert one_intake, f"U is not one intake, in A: {measured!r}"
    one_answer = (
        answered
        and _user_turns_of(stored_a, turn) == 1
        and _answers(stored_a) == answers_before + 1
        and (
            stored_b is None
            or (_user_turns_of(stored_b, turn), _answers(stored_b)) == (0, 0)
        )
    )
    recovery_gate({"one_answer_in_a": one_answer})
    assert one_answer, f"U was not answered once, in A: {measured!r}"
    assert not delivery.timeouts, f"A's status reads timed out: {delivery}"
    cleanup.judge()
