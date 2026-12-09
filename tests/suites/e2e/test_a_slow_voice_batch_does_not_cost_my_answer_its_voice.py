"""A reply batch still running when its deadline cancels it, then finishing, keeps my answer's voice.

**Defect (SW1, lead RCA at `d1b9e43`).** A reply's synthesis that delivers no
audio for 20 s is cancelled by the reply artifact deadline and retried. The
inference service answers the cancel of a batch it is still executing with
`cancelled{released: false}`, and the server read that acknowledgement as a
native wedge at once: the conversation's synthesizer was degraded for the rest
of its life, so the retry was failed permanently and the answer lost its voice
(`audio_failed`), although every such batch returned 1-2 s after the cancel.
The rule: a delegated batch is a wedge only if the service has not let it go
within the grace (20 s) after the cancel.

**Topology (real e2e).** `supervised_fault_server`: production mode (the wedge
path is wired only outside test mode), the image's watchdog, the real inference
service with real models, and `THERAPY_E2E_STALL_FAULT=1`, whose test-only route
`/api/testing/inference-synthesis-stall` has the service hold one conversation's
next live reply batch, after synthesizing it, until the cancel for it arrives,
then return it `_RETURN_AFTER_CANCEL_S` later with the audio it synthesized.

**Stimulus.** Turn 1 gives the conversation its name (the durable ACK) and is
answered and archived. Then the route arms the hold for that conversation, so
turn 2's reply's first batch is still executing when the 20 s deadline cancels
it, whatever the load, and returns 2 s after the cancel, inside the grace.

**Observation windows (G-17).** Every log record from the offset taken just
before arming. Deadline precondition: until the conversation's
`voice.reply_artifact_deadline`, at most the answer budget plus the deadline.
Archive: from the host first seeing that deadline, `_RETRY_BOUND_S` (the two
remaining attempts at deadline plus the longest retry delay each, plus the
held batch's 2 s after its cancel, plus two scheduler polls). Absence of a wedge:
until the later of the archive and the deadline plus the grace plus slack, so a
wedge declared at the grace's end is inside it. Page: `_PLAYBACK_CEILING_MS`
after the archive.

**Reddening values (G-8), printed before any gated assertion.** HEAD: a
`voice.synthesizer_degraded` for turn 2 about 0 s after its deadline, no
`voice.reply_archived` with audio for turn 2 within the retry bound, and turn
2's bubble with no playback control. A precondition that fails is a hole,
never a pass or a red: no hold, no deadline for the conversation, a cancel that
did not find the batch executing (the hold's `cancelled` witness outside its
start and end), or a batch that returned too late for the grace to judge it
(its end at or past the deadline plus the grace minus slack).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect

from tests.suites.e2e.carrier_guards import reply_observation_ms
from tests.suites.e2e.inference_fault import (
    be_answered,
    client_turn_id,
    first_record,
    log_offset,
    records,
    stall_the_next_synthesis_batch,
)
from tests.utils.gate_marker import print_gate_assertion

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_STALL_EVENT: Final = "inference.synthesis_stall"
_DEADLINE_EVENT: Final = "voice.reply_artifact_deadline"
_DEGRADED_EVENT: Final = "voice.synthesizer_degraded"
_ARCHIVED_EVENT: Final = "voice.reply_archived"
_REQUEST_EVENT: Final = "inference.request"

#: The shipped artifact deadline, wedge grace, retry policy and scheduler poll.
_DEADLINE_S: Final = 20.0
_WEDGE_GRACE_S: Final = 20.0
_MAX_ATTEMPTS: Final = 3
_RETRY_MAX_S: Final = 5.0
_SCHEDULER_POLL_S: Final = 1.0
#: How long after its cancel the held batch returns: well inside the grace.
_RETURN_AFTER_CANCEL_S: Final = 2.0
_RETRY_BOUND_S: Final = (
    (_MAX_ATTEMPTS - 1) * (_DEADLINE_S + _RETRY_MAX_S)
    + _RETURN_AFTER_CANCEL_S
    + 2 * _SCHEDULER_POLL_S
)
_WEDGE_WINDOW_SLACK_S: Final = 5.0

_CONNECT_CEILING_MS: Final = 60_000
_ANSWER_BUDGET_MS: Final = reply_observation_ms()
_PLAYBACK_CEILING_MS: Final = 15_000

_PLAYBACK_CONTROL = """
(index) => {
  const bubble = document.querySelectorAll('.msg.assistant')[index];
  const control = bubble ? bubble.querySelector('.play-button') : null;
  return Boolean(control && control.getAttribute('data-audio-url'));
}
"""


def test_a_slow_voice_batch_does_not_cost_my_answer_its_voice(
    speaking_page: Page,
    supervised_fault_server: str,
    supervised_fault_server_log_path: Path,
) -> None:
    page = speaking_page
    server = supervised_fault_server
    log_path = supervised_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )

    # Turn 1: the durable ACK names the conversation; its reply finishes first,
    # so the armed batch can only be turn 2's.
    turn_one_start = log_offset(log_path)
    be_answered(page, "turn 1", timeout_ms=_ANSWER_BUDGET_MS)
    page.wait_for_function(
        "() => typeof openSessionId === 'string' && openSessionId.length > 0",
        timeout=_ANSWER_BUDGET_MS,
    )
    session_id = str(page.evaluate("() => openSessionId"))
    turn_one = client_turn_id(page, session_id, 0)
    turn_one_archived = first_record(
        log_path,
        turn_one_start,
        lambda r: (
            r.get("event.name") == _ARCHIVED_EVENT and r.get("turn_id") == turn_one
        ),
        _ANSWER_BUDGET_MS / 1000,
    )
    assert turn_one_archived is not None, (
        "turn 1's reply never finished, so the armed batch could be its own"
    )

    window_start = log_offset(log_path)
    status, body = stall_the_next_synthesis_batch(
        server, session_id, _RETURN_AFTER_CANCEL_S
    )
    assert status == 200, f"the synthesis stall was not armed: {status} {body}"

    reply_index = be_answered(page, "turn 2", timeout_ms=_ANSWER_BUDGET_MS)
    turn_two = client_turn_id(page, session_id, 1)
    deadline_record = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _DEADLINE_EVENT and r.get("session_id") == session_id
        ),
        _ANSWER_BUDGET_MS / 1000 + _DEADLINE_S,
    )
    deadline_seen_at = time.monotonic()
    archived = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _ARCHIVED_EVENT
            and r.get("turn_id") == turn_two
            and r.get("outcome") == "archived"
            and int(r.get("count") or 0) > 0
        ),
        _RETRY_BOUND_S,
    )
    archived_seen_at = time.monotonic()
    serving_instance = (
        deadline_record.get("service.instance.id") if deadline_record else None
    )

    def wedge(record: dict[str, Any]) -> bool:
        if record.get("event.name") != _DEGRADED_EVENT:
            return False
        if record.get("turn_id") == turn_two:
            return True
        return record.get("turn_id") is None and (
            record.get("service.instance.id") == serving_instance
        )

    wedge_window_s = max(
        0.0,
        deadline_seen_at + _WEDGE_GRACE_S + _WEDGE_WINDOW_SLACK_S - time.monotonic(),
    )
    wedged = first_record(log_path, window_start, wedge, wedge_window_s)
    wedge_window_closed_at = time.monotonic()
    playback = False
    if archived is not None:
        try:
            page.wait_for_function(
                _PLAYBACK_CONTROL, arg=reply_index, timeout=_PLAYBACK_CEILING_MS
            )
            playback = True
        except PlaywrightTimeoutError:
            playback = False

    window = records(log_path, window_start)
    stall = [
        (index, record)
        for index, record in enumerate(window)
        if record.get("event.name") == _STALL_EVENT
        and record.get("session_id") == session_id
    ]
    started = [
        (index, record) for index, record in stall if record.get("outcome") == "started"
    ]
    cancelled = [
        (index, record)
        for index, record in stall
        if record.get("outcome") == "cancelled"
    ]
    ended = [
        (index, record) for index, record in stall if record.get("outcome") == "ended"
    ]
    deadline_index = next(
        (
            index
            for index, record in enumerate(window)
            if record.get("event.name") == _DEADLINE_EVENT
            and record.get("session_id") == session_id
        ),
        None,
    )
    cancelled_synthesis = [
        record
        for record in window
        if record.get("event.name") == _REQUEST_EVENT
        and record.get("operation") == "synthesize"
        and record.get("session_id") == session_id
        and record.get("outcome") == "cancelled"
    ]
    instance_records = [
        record
        for record in window
        if serving_instance is not None
        and record.get("service.instance.id") == serving_instance
    ]
    degraded_anywhere = [
        record for record in window if record.get("event.name") == _DEGRADED_EVENT
    ]
    witness: dict[str, object] = {
        "session_id": session_id,
        "turn_one": turn_one,
        "turn_two": turn_two,
        "serving_instance": serving_instance,
        "return_after_cancel_s": _RETURN_AFTER_CANCEL_S,
    }

    print(f"[slow-batch] arm status={status} body={json.dumps(body)}")
    print(
        f"[slow-batch] stall={[(i, r.get('outcome'), r.get('monotonic_ns')) for i, r in stall]}"
    )
    print(
        f"[slow-batch] deadline index={deadline_index} record={json.dumps(deadline_record)}"
    )
    print(f"[slow-batch] cancelled synthesis={json.dumps(cancelled_synthesis)[:1000]}")
    print(f"[slow-batch] archived={json.dumps(archived)}")
    print(
        f"[slow-batch] wedged={json.dumps(wedged)} degraded_anywhere={len(degraded_anywhere)}"
    )
    print(
        f"[slow-batch] archive after deadline seen "
        f"{archived_seen_at - deadline_seen_at:.1f} s (bound {_RETRY_BOUND_S} s); "
        f"wedge window closed {wedge_window_closed_at - deadline_seen_at:.1f} s after it "
        f"(grace {_WEDGE_GRACE_S} s); instance records={len(instance_records)}; "
        f"playback={playback}"
    )

    # Preconditions: the armed batch ran across the deadline's cancel.
    assert len(started) == 1, f"the armed batch did not start once: {stall}"
    assert len(cancelled) == 1, f"the held batch never received its cancel: {stall}"
    assert len(ended) == 1, f"the armed batch did not end once: {stall}"
    started_ns, cancelled_ns, ended_ns = (
        int(witnessed[0][1]["monotonic_ns"])
        for witnessed in (started, cancelled, ended)
    )
    assert started_ns < cancelled_ns < ended_ns, (
        f"the cancel did not find the batch executing: {stall}"
    )
    assert deadline_record is not None, (
        f"turn 2's reply never reached its artifact deadline: the cancel this "
        f"test needs never happened (stall {stall})"
    )
    assert deadline_index is not None
    assert deadline_record.get("outcome") == "retrying", deadline_record
    assert started[0][0] < deadline_index < ended[0][0], (
        f"the deadline (record {deadline_index}) did not land inside the held "
        f"batch (records {started[0][0]}..{ended[0][0]})"
    )
    returned_after_deadline_s = (
        datetime.fromisoformat(str(ended[0][1]["timestamp"]))
        - datetime.fromisoformat(str(deadline_record["timestamp"]))
    ).total_seconds()
    print(
        f"[slow-batch] held batch returned {returned_after_deadline_s:.3f} s after the deadline"
    )
    assert returned_after_deadline_s < _WEDGE_GRACE_S - _WEDGE_WINDOW_SLACK_S, (
        f"the held batch returned {returned_after_deadline_s:.3f} s after the deadline, "
        f"too late for a {_WEDGE_GRACE_S} s grace to judge"
    )
    assert cancelled_synthesis, "the service never saw the reply's cancel"
    # Positive witness for the absence below: this worker's records are captured.
    assert instance_records, f"no record of instance {serving_instance} in the window"

    print_gate_assertion(
        "AC-4",
        "a_batch_returning_after_its_cancel_is_not_a_wedge",
        {"no_synthesizer_degraded": wedged is None},
        start="arm",
        end="deadline + grace + slack",
        measured={
            "wedged": wedged,
            "window_s": wedge_window_closed_at - deadline_seen_at,
        },
        witness=witness,
    )
    assert wedged is None, (
        f"a batch that returned inside the {_WEDGE_GRACE_S} s grace was declared "
        f"a wedge: {wedged}"
    )
    print_gate_assertion(
        "AC-4",
        "the_retried_reply_keeps_its_voice",
        {"reply_audio_archived": archived is not None},
        start="deadline seen",
        end=f"+{_RETRY_BOUND_S} s",
        measured={
            "archived": archived,
            "after_deadline_s": archived_seen_at - deadline_seen_at,
        },
        witness=witness,
    )
    assert archived is not None, (
        f"turn 2's reply was never archived with its audio within the "
        f"{_RETRY_BOUND_S} s retry bound"
    )
    print_gate_assertion(
        "AC-4",
        "the_answer_offers_its_voice_on_the_page",
        {"playback_control": playback},
        start="archived",
        end=f"+{_PLAYBACK_CEILING_MS} ms",
        measured={"reply_index": reply_index, "playback": playback},
        witness=witness,
    )
    assert playback, (
        f"turn 2's answer (bubble {reply_index}) never offered a playback control"
    )
