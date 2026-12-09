"""My answer's voice goes before my next words are heard, when another conversation held the voice.

**Defect (SW2 R3, design D2).** One inference service serves every conversation's
speech. Until R3 it served any live decode before any reply's voice: while
another conversation's slow reply batch held synthesis, my newer utterance was
decoded at once in a lane of its own, and my reply, already waiting, then waited
out that decode too, so its words showed alone. The rule (D1 + D2): one speech
slot, handed on at each unit boundary by due time, and a live unit that has
waited W (6 s) goes first; a reply is held for its own conversation's newer
utterance only until it has waited W.

**Topology (real e2e).** `due_time_fault_server`: `supervised_fault_server`
(production mode, two conversation workers, the real inference service with
real models under its supervisor), its reply batch suspect time S at 40 s so
the slot is not lent during the hold below (the hang bound H stays 45 s), and
`THERAPY_E2E_STALL_FAULT=1`, whose test-only route holds one conversation's
next live reply batch, after synthesizing it, until the cancel for it arrives,
then returns it `_RETURN_AFTER_CANCEL_S` later, and
`THERAPY_E2E_LIFECYCLE_FAULT=1`, whose `hold_after_canonical_commit` seam parks
A's stored reply before it is voiced.

**Stimulus.** Two pages, two people. B's turn 1 names its conversation and is
answered and archived. The route arms B's next live batch and the seam A's
reply. B speaks turn 2 while A speaks turn 1. B releases first, so A's decode
queues behind B's and runs before B's reply batch starts. B's batch is held
(its `started` witness) until B's own 20 s quiet deadline cancels it, then
returns `_RETURN_AFTER_CANCEL_S` later: the unit boundary. A's reply, staged at
the seam, is let go once B's batch is held, so it reaches the slot during the
hold whatever B's real model took to answer (5.9 s to 8.5 s after B was heard
in certification runs, either side of A's own answer); as soon as A's reply
words are handed on, A speaks again, so A's newer utterance also waits at the
boundary.

**The lever.** `_RETURN_AFTER_CANCEL_S` = 0.2 s: the boundary comes before B's
retried reply asks again (its retry waits at least 0.5 s), so at the boundary
only A's work waits. B's hold is ~21 s, under S (40 s) and H (45 s).

**Not gated, printed as observations.** Whether A's words show alone before its
voice (a text-only preview), and when its first audio arrives: the held batch
alone eats ≥ 15 s of A's 20 s text hold, so the preview is a property of this
stimulus, not of the rule, and "first audio before the hold" would sit within
~1-2 s of its bound and flake. Also printed: the rule of each later unit of A's
reply (expect `shown` once the preview is out). Later sentences of a reply are
asked for one at a time and do not inherit its wait, so A's newer decode may
take the slot between them (spec row "newer utterance still goes ahead ... at a
batch boundary"; a lead-recorded follow-up).

**Observation windows (G-17).** Every record from the offset taken before
arming. B's hold: from B's turn 2 until its `started` witness, at most the
answer budget. A's reply hand-off: from A's stored turn 1, at most the answer
budget. A's archives: from A's turn 2, at most B's deadline plus the answer
budget. Absences (deadline, hang suspected, wedged): from the arm until
`_ABSENCE_SLACK_S` after both of A's answers are archived.

**Reddening values (G-8), printed before any gated assertion.** HEAD: A's newer
decode starts beside B's held batch, before A's reply's first unit ("live STT
first"), so `reply_first_start < newer_decode_start` is false; the mutation
(decodes ranked ahead of everything) the same, at the boundary. A precondition
that fails is a hole, never a pass or a red: any `inference.wedged`; B's batch
not held, cancelled and returned once; A's reply not enqueued inside B's hold,
or not waiting at least W at the boundary (the wait is printed); A's newer
decode not enqueued after A's reply and before the boundary.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import pytest
from playwright.sync_api import expect

from tests.suites.e2e.inference_fault import (
    ANSWER_BUDGET_MS,
    SPEAKING_MS,
    client_turn_id,
    first_record,
    log_offset,
    records,
    say_the_sentence,
    stall_the_next_synthesis_batch,
)
from tests.suites.e2e.lifecycle_carriers import drive_seam, wait_for_held
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.gate_void import declare_void

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_STALL_EVENT: Final = "inference.synthesis_stall"
_WEDGED_EVENT: Final = "inference.wedged"
_DEADLINE_EVENT: Final = "voice.reply_artifact_deadline"
_SUSPECTED_EVENT: Final = "voice.inference_hang_suspected"
_ARCHIVED_EVENT: Final = "voice.reply_archived"
_REQUEST_EVENT: Final = "inference.request"
_DISPATCH_EVENT: Final = "inference.dispatch"
_HEARD_EVENT: Final = "voice.recording_heard_out"
_WORDS_SENT_EVENT: Final = "voice.reply_words_sent"
_TURN_EVENT: Final = "voice.turn"

#: D2's caps, as shipped: a live unit's (W) and departing work's (W_dep).
_LIVE_WAIT_S: Final = 6.0
_DEPARTING_WAIT_S: Final = 20.0
_LIVE: Final = frozenset({"live_stt", "live_tts", "live_recall"})
#: How long after its cancel B's held batch returns: the lever (module docstring).
_RETURN_AFTER_CANCEL_S: Final = 0.2
_ANSWER_BUDGET_S: Final = ANSWER_BUDGET_MS / 1000
_ABSENCE_SLACK_S: Final = 3.0
_CONNECT_CEILING_MS: Final = 60_000
#: Parks A's stored reply before it is voiced, until B's batch is held.
_STAGING_SEAM: Final = "hold_after_canonical_commit"
_STAGING_DEADLINE_S: Final = 180.0

#: Keeps each reply message the page reads off the data channel, before it is
#: drawn: `transcript` (words, with audio or alone) or `transcript_audio` (the
#: voice for words that showed alone). `app.js` is a classic script, so the bare
#: call it makes resolves to this replacement.
_WATCH_REPLIES: Final = """
() => {
  window.__replyMessages = [];
  const original = window.upgradePersistedMessage;
  if (typeof original !== "function") return false;
  window.upgradePersistedMessage = function (role, text, message) {
    if (role === "assistant") {
      window.__replyMessages.push({
        type: message && message.type,
        id: message ? message.id ?? null : null,
        hasAudio: Boolean(message && message.has_audio),
        at: Date.now(),
      });
    }
    return original.apply(this, arguments);
  };
  return true;
}
"""


def _at(record: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(record["timestamp"]))


def _ms(milliseconds: object) -> timedelta:
    return timedelta(milliseconds=float(cast("float", milliseconds)))


def _enqueued_at(request: dict[str, Any]) -> datetime:
    """When the service took the request: its end, less its run and its wait."""
    return _at(request) - _ms(request["duration_ms"]) - _ms(request["queue_ms"])


def _started_by(request: dict[str, Any]) -> datetime:
    """The latest its first unit can have started: its end less its run time."""
    return _at(request) - _ms(request["duration_ms"])


def _start_a_conversation(page: Page) -> None:
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )


def _open_session(page: Page) -> str:
    """The conversation the page has open, once its first turn has named it."""
    page.wait_for_function(
        "() => typeof openSessionId === 'string' && openSessionId.length > 0",
        timeout=ANSWER_BUDGET_MS,
    )
    return str(page.evaluate("() => openSessionId"))


def _archived(log_path: Path, start: int, turn: str, ceiling_s: float) -> Any:
    return first_record(
        log_path,
        start,
        lambda r: (
            r.get("event.name") == _ARCHIVED_EVENT
            and r.get("turn_id") == turn
            and r.get("outcome") == "archived"
            and int(r.get("count") or 0) > 0
        ),
        ceiling_s,
    )


def _require_boundary_preconditions(
    started: datetime,
    ended: datetime,
    a_reply: dict[str, Any],
    a_newer_decode: dict[str, Any] | None,
) -> None:
    """Declare VOID unless A's reply and newer decode both waited at B's boundary."""
    reply_enqueued = _enqueued_at(a_reply)
    evidence: dict[str, object] = {
        "hold_started": started.isoformat(),
        "hold_ended": ended.isoformat(),
        "a_reply_enqueued": reply_enqueued.isoformat(),
    }
    if not started < reply_enqueued < ended:
        declare_void(
            "precondition",
            "A's reply did not reach the slot while B's batch held it",
            evidence,
            pending={},
            explains={},
        )
    waited_at_boundary_s = (ended - reply_enqueued).total_seconds()
    print(f"[due-time] a reply waited {waited_at_boundary_s:.3f} s at the boundary")
    evidence["a_reply_waited_s"] = waited_at_boundary_s
    if waited_at_boundary_s < _LIVE_WAIT_S:
        declare_void(
            "precondition",
            f"A's reply waited under W ({_LIVE_WAIT_S} s) at the boundary",
            evidence,
            pending={},
            explains={},
        )
    if a_newer_decode is None:
        declare_void(
            "precondition",
            "A's newer utterance was never decoded",
            evidence,
            pending={},
            explains={},
        )
    evidence["a_newer_decode_enqueued"] = _enqueued_at(a_newer_decode).isoformat()
    if _enqueued_at(a_newer_decode) >= ended:
        declare_void(
            "precondition",
            "A's newer utterance did not wait at the boundary",
            evidence,
            pending={},
            explains={},
        )


def _consistent_with_d2(dispatch: dict[str, Any]) -> bool:
    """A dispatch's rule agrees with its own priority and measured wait (D2)."""
    rule, priority = dispatch.get("rule"), dispatch.get("priority")
    waited_s = float(dispatch.get("slot_wait_ms") or 0.0) / 1000
    if rule == "shown":
        return priority == "live_tts" and dispatch.get("operation") in (
            "prepare",
            "synthesize",
        )
    if rule == "waited_w":
        return priority in _LIVE and waited_s >= _LIVE_WAIT_S
    if rule == "waited_w_dep":
        return priority == "departing" and waited_s >= _DEPARTING_WAIT_S
    if rule == "due_time":
        return priority in _LIVE and waited_s < _LIVE_WAIT_S
    if rule == "departing":
        return priority == "departing" and waited_s < _DEPARTING_WAIT_S
    return rule == "background" and priority == "background"


def test_my_answer_is_spoken_before_my_next_words_are_heard_behind_another_conversations_voice(
    speaking_page: Page,
    another_speaking_page: Page,
    due_time_fault_server: str,
    due_time_fault_server_log_path: Path,
) -> None:
    page_b, page_a = speaking_page, another_speaking_page
    server = due_time_fault_server
    log_path = due_time_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"
    page_b.goto(f"{server}/")
    page_a.goto(f"{server}/")

    # Conversation B, turn 1: named, answered and archived, so the armed batch
    # can only be its turn 2's.
    _start_a_conversation(page_b)
    b_turn_one_start = log_offset(log_path)
    say_the_sentence(page_b)
    b_session = _open_session(page_b)
    b_turn_one = client_turn_id(page_b, b_session, 0)
    assert (
        _archived(log_path, b_turn_one_start, b_turn_one, _ANSWER_BUDGET_S) is not None
    ), "B's turn 1 reply never finished, so the armed batch could be its own"

    _start_a_conversation(page_a)
    assert page_a.evaluate(_WATCH_REPLIES), "the page's reply watch did not install"
    a_session = _open_session(page_a)
    assert a_session != b_session, "A's page reopened B's conversation"

    window_start = log_offset(log_path)
    status, body = stall_the_next_synthesis_batch(
        server, b_session, _RETURN_AFTER_CANCEL_S
    )
    assert status == 200, f"the synthesis stall was not armed: {status} {body}"
    staging = drive_seam(
        server, _STAGING_SEAM, "arm", session_id=a_session, deadline_s=_STAGING_DEADLINE_S
    )
    assert staging.get("outcome") == "armed", f"A's reply seam was not armed: {staging}"

    # Queue A's decode just behind B's while B is still preparing its reply.
    for page in (page_b, page_a):
        box = page.locator("#mic").bounding_box()
        assert box is not None, "the microphone button was not on screen to press"
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.down()
    page_b.wait_for_timeout(SPEAKING_MS)
    page_b.mouse.up()
    page_a.wait_for_timeout(200)
    page_a.mouse.up()
    b_turn_two = client_turn_id(page_b, b_session, 1)
    b_heard = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _HEARD_EVENT and r.get("turn_id") == b_turn_two
        ),
        _ANSWER_BUDGET_S,
    )
    assert b_heard is not None, "B's turn 2 was never heard out: a hole"
    b_held = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _STALL_EVENT
            and r.get("session_id") == b_session
            and r.get("outcome") == "started"
        ),
        _ANSWER_BUDGET_S,
    )
    assert b_held is not None, "B's reply batch was never held: a hole, not a result"

    a_turn_one = client_turn_id(page_a, a_session, 0)
    a_staged = wait_for_held(
        log_path,
        window_start,
        _STAGING_SEAM,
        within_s=_ANSWER_BUDGET_S,
        session_id=a_session,
    )
    assert a_staged is not None, "A's reply never reached its seam: a hole"
    released = drive_seam(server, _STAGING_SEAM, "release", session_id=a_session)
    assert released.get("outcome") == "released", f"A's reply was not let go: {released}"

    # A's newer utterance, as soon as A's reply words are handed on.
    a_heard = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _HEARD_EVENT and r.get("turn_id") == a_turn_one
        ),
        _ANSWER_BUDGET_S,
    )
    assert a_heard is not None, "A's turn 1 was never heard out: a hole"
    a_worker = a_heard.get("service.instance.id")
    a_words = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _WORDS_SENT_EVENT
            and r.get("service.instance.id") == a_worker
            and _at(r) > _at(a_heard)
        ),
        _ANSWER_BUDGET_S,
    )
    assert a_words is not None, "A's reply words were never handed on: a hole"
    a_newer_start = log_offset(log_path)
    say_the_sentence(page_a)
    a_turn_two = client_turn_id(page_a, a_session, 1)
    a_reply_archived = _archived(log_path, window_start, a_turn_one, _ANSWER_BUDGET_S)
    a_newer_archived = _archived(log_path, a_newer_start, a_turn_two, _ANSWER_BUDGET_S)
    late = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _DEADLINE_EVENT and r.get("session_id") == a_session
        ),
        _ABSENCE_SLACK_S,
    )
    replies_seen: list[dict[str, Any]] = page_a.evaluate("() => window.__replyMessages")

    window = records(log_path, window_start)
    stall = [
        r
        for r in window
        if r.get("event.name") == _STALL_EVENT and r.get("session_id") == b_session
    ]
    witnessed = {
        outcome: [r for r in stall if r.get("outcome") == outcome]
        for outcome in ("started", "cancelled", "ended")
    }
    wedged = [r for r in window if r.get("event.name") == _WEDGED_EVENT]
    a_requests = [
        r
        for r in window
        if r.get("event.name") == _REQUEST_EVENT and r.get("session_id") == a_session
    ]
    a_syntheses = sorted(
        (r for r in a_requests if r.get("operation") == "synthesize"), key=_enqueued_at
    )
    a_decodes = sorted(
        (r for r in a_requests if r.get("operation") == "transcribe"), key=_enqueued_at
    )
    a_deadlines = [
        r
        for r in window
        if r.get("event.name") == _DEADLINE_EVENT and r.get("session_id") == a_session
    ]
    a_suspected = [
        r
        for r in window
        if r.get("event.name") == _SUSPECTED_EVENT
        and r.get("turn_id") in (a_turn_one, a_turn_two)
    ]
    a_newer_answers = [
        r
        for r in window
        if r.get("event.name") == _ARCHIVED_EVENT
        and r.get("turn_id") == a_turn_two
        and r.get("outcome") == "archived"
    ]
    dispatches = [r for r in window if r.get("event.name") == _DISPATCH_EVENT]
    a_turns = [
        r
        for r in window
        if r.get("event.name") == _TURN_EVENT
        and r.get("service.instance.id") == a_worker
    ]
    witness: dict[str, object] = {
        "b_session": b_session,
        "a_session": a_session,
        "a_turns": [a_turn_one, a_turn_two],
        "return_after_cancel_s": _RETURN_AFTER_CANCEL_S,
        "a_staged": a_staged,
        "a_released": released,
    }

    print(f"[due-time] arm status={status} body={json.dumps(body)}")
    print(
        f"[due-time] b stall={[(r.get('outcome'), r.get('timestamp')) for r in stall]}"
    )
    print(f"[due-time] a requests={json.dumps(a_requests)[:3000]}")
    print(
        "[due-time] dispatches="
        + json.dumps(
            [
                (
                    r.get("timestamp"),
                    r.get("operation"),
                    r.get("rule"),
                    str(r.get("session_id"))[:8],
                    r.get("slot_wait_ms"),
                )
                for r in dispatches
            ]
        )
    )
    print(f"[due-time] a replies seen={json.dumps(replies_seen)}")
    print(f"[due-time] a stt phase_ms={[r.get('phase_ms') for r in a_turns]}")
    print(
        "[due-time] reddening values: A's newer decode starting before A's reply's "
        "first unit (HEAD and the mutation: live STT first); a boundary rule other "
        "than waited_w; a dispatch whose rule disagrees with its wait; A's newer "
        "turn archived other than once; A's reply not archived, or a reply request "
        "of A's cancelled or failed (a second attempt); any A deadline, hang "
        "suspicion or verdict"
    )

    # Preconditions: holes, never results.
    assert not wedged, f"the service was judged wedged: the 45 s bound fired: {wedged}"
    for outcome, found in witnessed.items():
        assert len(found) == 1, f"B's held batch was not {outcome} once: {stall}"
    started, ended = _at(witnessed["started"][0]), _at(witnessed["ended"][0])
    assert a_syntheses, "A's reply never reached the inference service: a hole"
    assert len(a_decodes) >= 2, f"A's two utterances were not both decoded: {a_decodes}"
    a_reply = a_syntheses[0]
    a_newer_decode = next(
        (r for r in a_decodes if _enqueued_at(r) > _enqueued_at(a_reply)), None
    )
    _require_boundary_preconditions(started, ended, a_reply, a_newer_decode)
    assert a_newer_decode is not None

    reply_first_start = _started_by(a_reply)
    newer_decode_start = _started_by(a_newer_decode)
    order: dict[str, object] = {
        "reply_first_start": reply_first_start.isoformat(),
        "newer_decode_start": newer_decode_start.isoformat(),
        "boundary": ended.isoformat(),
    }
    print(f"[due-time] order={order}")
    print_gate_assertion(
        "AC-4",
        "my_waiting_answer_is_served_before_my_newer_words",
        {"reply_first": reply_first_start < newer_decode_start},
        start="B's batch held",
        end="A's newer turn archived",
        measured=order,
        witness=witness,
    )
    assert reply_first_start < newer_decode_start, (
        f"my newer words were decoded before my waiting answer's voice: {order}"
    )

    after = [r for r in dispatches if _at(r) >= ended]
    a_reply_dispatch = next(
        (r for r in after if r.get("session_id") == a_session), None
    )
    print_gate_assertion(
        "AC-4",
        "the_slot_hands_my_answer_on_for_its_wait",
        {
            "boundary_rule_waited_w": a_reply_dispatch is not None
            and a_reply_dispatch.get("rule") == "waited_w"
            and a_reply_dispatch.get("operation") in ("prepare", "synthesize")
        },
        start="the boundary",
        end="A's first unit after it",
        measured={"a_first_after_boundary": a_reply_dispatch},
        witness=witness,
    )
    assert a_reply_dispatch is not None, "nothing of A's ran after the boundary"
    assert a_reply_dispatch.get("operation") in ("prepare", "synthesize"), (
        f"A's first unit after the boundary was not its reply: {a_reply_dispatch}"
    )
    assert a_reply_dispatch.get("rule") == "waited_w", a_reply_dispatch

    inconsistent = [r for r in dispatches if not _consistent_with_d2(r)]
    print_gate_assertion(
        "AC-4",
        "every_dispatch_follows_its_due_time_rule",
        {"all_consistent": not inconsistent, "dispatches_seen": bool(dispatches)},
        start="arm",
        end="A's newer turn archived",
        measured={"inconsistent": inconsistent, "count": len(dispatches)},
        witness=witness,
    )
    # Positive witness for the absence: the window holds dispatches at all.
    assert dispatches, "no dispatch was logged in the window"
    assert not inconsistent, f"dispatches disagreeing with D2: {inconsistent}"

    unsuccessful = [r for r in a_syntheses if r.get("outcome") != "success"]
    print_gate_assertion(
        "AC-4",
        "my_answers_voice_is_archived_on_its_first_attempt",
        {
            "reply_archived": a_reply_archived is not None,
            "no_request_cancelled_or_failed": not unsuccessful,
        },
        start="A's reply handed on",
        end="A's newer turn archived",
        measured={"archived": a_reply_archived, "unsuccessful": unsuccessful},
        witness=witness,
    )
    assert a_reply_archived is not None, "my answer was never archived with its voice"
    assert not unsuccessful, (
        f"my answer's synthesis was cancelled or failed: {unsuccessful}"
    )

    print_gate_assertion(
        "AC-4",
        "my_newer_words_are_answered_once",
        {"answered_once": len(a_newer_answers) == 1},
        start="A's turn 2",
        end="its archive",
        measured={"archives": a_newer_answers, "first": a_newer_archived},
        witness=witness,
    )
    assert len(a_newer_answers) == 1, (
        f"my newer words were answered {len(a_newer_answers)} times"
    )

    print_gate_assertion(
        "AC-4",
        "my_answers_are_never_failed",
        {
            "no_deadline": not a_deadlines,
            "no_hang_suspected": not a_suspected,
            "no_verdict": not wedged,
        },
        start="arm",
        end=f"both archives + {_ABSENCE_SLACK_S} s",
        measured={
            "deadlines": a_deadlines,
            "late_deadline": late,
            "suspected": a_suspected,
        },
        witness=witness,
    )
    assert not a_deadlines, (
        f"my answer was expired as a failed synthesis: {a_deadlines}"
    )
    assert not a_suspected, f"my answer's batch was suspected hung: {a_suspected}"

    # Observations, not gated (module docstring): the preview, the first audio,
    # and the rules that served the rest of A's reply.
    handed_on = _at(a_words)
    shown_alone = next(
        (
            m
            for m in replies_seen
            if m.get("type") == "transcript" and not m.get("hasAudio")
        ),
        None,
    )
    preview_s = (
        None
        if shown_alone is None
        else float(shown_alone["at"]) / 1000 - handed_on.timestamp()
    )
    first_audio_s = (_at(a_reply) - handed_on).total_seconds()
    reply_rules = [
        (r.get("operation"), r.get("rule"))
        for r in after
        if r.get("session_id") == a_session
        and r.get("operation") in ("prepare", "synthesize")
    ]
    print(
        f"[due-time] observed: preview_after_handoff_s={preview_s} "
        f"first_audio_after_handoff_s={first_audio_s:.3f} "
        f"a_reply_unit_rules_after_boundary={reply_rules}"
    )
