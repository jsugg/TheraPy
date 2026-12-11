"""A reply batch that hangs gets the voice service replaced, and my answer still keeps its voice.

**Defect (SW2 R2, design D4-D6).** A native call in the shared inference service
that never returns left the service answering `hello` (Whisper and Kokoro release
the GIL), so nothing replaced it; the conversation's worker instead declared its
own synthesizer degraded once a cancelled batch outlived SW1's 20 s grace, and
every later attempt of the reply failed for good: the answer lost its voice.
The rule: the service bounds each native call (a reply batch: 45 s), and past
it fails every job `wedged` and ends itself; the supervisor replaces it, saying
why; in inference-service mode the worker never degrades its synthesizer, and a
reply its service failed is retried once a `hello` answers warm.

**Topology (real e2e).** `supervised_fault_server`: production mode, the image's
watchdog, the real inference service with real models under its real
supervisor, and `THERAPY_E2E_STALL_FAULT=1`, whose test-only route
`/api/testing/inference-synthesis-stall` arms one conversation's next live
reply batch: synthesized, then held until its cancel arrives, then returned
`_RETURN_AFTER_CANCEL_S` later.

**How the seam is armed.** `seconds = _RETURN_AFTER_CANCEL_S = 40`: the reply's
20 s quiet deadline cancels the held batch about 20 s into it, so it would
return ~60 s into its run (the seam's own cap, `MAX_STALL_FAULT_S`, bounds a
cancel that never comes). The shipped 45 s batch bound falls inside that hold:
the service's verdict, not the seam, ends it.

**Stimulus.** Turn 1 names the conversation and is answered and archived. The
service's pid is read, the route arms the hold, and turn 2's reply's first
batch is held.

**Observation windows (G-17).** Every record from the offset taken just before
arming. Hold: from turn 2 until its `started` witness, the answer budget. Verdict:
from that witness, the bound plus `_VERDICT_SLACK_S`. Replacement: from the
verdict, `_VERDICT_SLACK_S`. Archive: from the verdict, `_ARCHIVE_CEILING_S` (the
replacement's warm-up, bounded by the configured warm-up horizon the deferred
reply waits out, plus a retry and its synthesis). Absences (`voice.synthesizer_degraded`, `inference.unresponsive`):
from the arm until the archive plus `_ABSENCE_SLACK_S`, each paired with a
positive witness in the same window; the host stall observer's is guest pulses
arriving across it, from the arm to the read, no further apart than
`_RELAY_GAP_S`. Page: `_PLAYBACK_CEILING_MS` after the archive.

**Reddening values (G-8), printed before any gated assertion.** HEAD: no
`inference.wedged` and no `inference.replaced` (nothing bounds the batch; the
seam returns it ~60 s in), the service's pid unchanged, and a
`voice.synthesizer_degraded` for turn 2 at the grace (~40 s). A precondition
that fails is a hole, never a pass or a red: no hold `started`, no deadline
cancel for the conversation inside the hold, or the hold's `cancelled` witness
missing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect

from tests.suites.e2e.carrier_guards import armed_batch_boundary, reply_observation_ms
from tests.suites.e2e.inference_fault import (
    be_answered,
    client_turn_id,
    first_record,
    inference_hello,
    log_offset,
    records,
    say_the_sentence,
    stall_the_next_synthesis_batch,
)
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.r2_evidence import HostStallObserver, r2_findings
from therapy.inference.client import warm_timeout_s
from therapy.memory.store import CONNECT_TIMEOUT_S
from therapy.observability.stall_dump import StallDumpSettings
from therapy.observability.stall_evidence import STALL_EVIDENCE_FILE
from therapy.voice.recovery_policy import VOICE_REPLY_OUTER_BOUND_S, voice_commit_wait_s

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_STALL_EVENT: Final = "inference.synthesis_stall"
_WEDGED_EVENT: Final = "inference.wedged"
_REPLACED_EVENT: Final = "inference.replaced"
_DEADLINE_EVENT: Final = "voice.reply_artifact_deadline"
_SUSPECTED_EVENT: Final = "voice.inference_hang_suspected"
_DEGRADED_EVENT: Final = "voice.synthesizer_degraded"
_ARCHIVED_EVENT: Final = "voice.reply_archived"

#: The shipped reply batch bound (D4) and the deferred reply's wait for a warm service (D6).
_BATCH_BOUND_S: Final = 45.0
_RECOVERY_BOUND_S: Final = warm_timeout_s()
#: How long after its cancel the held batch would return: past the bound.
_RETURN_AFTER_CANCEL_S: Final = 40.0
_VERDICT_SLACK_S: Final = 15.0
#: The replacement's warm-up (bounded by the worker's wait), then one retry.
_ARCHIVE_CEILING_S: Final = (
    _RECOVERY_BOUND_S + VOICE_REPLY_OUTER_BOUND_S + voice_commit_wait_s(CONNECT_TIMEOUT_S)
)
_ABSENCE_SLACK_S: Final = 5.0
#: The widest gap between guest pulses the observer may see and still have been
#: watching: one guest poll, one poll of phase between the two, one of slack.
_RELAY_GAP_S: Final = 3 * StallDumpSettings().poll_s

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


def _at(record: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(record["timestamp"]))


@pytest.fixture
def r2_guest_relay(
    supervised_fault_server: str,
    supervised_fault_server_data_dir: Path,
) -> Iterator[HostStallObserver]:
    """Read the supervised guest witness independently of Playwright and HTTP."""
    del supervised_fault_server  # fixture dependency starts the writer
    observer = HostStallObserver(
        supervised_fault_server_data_dir / STALL_EVIDENCE_FILE,
        guest_poll_s=StallDumpSettings().poll_s,
        # Retain turn two through the final liveness check, including the armed-batch wait.
        history_s=_ANSWER_BUDGET_MS / 1000 + _BATCH_BOUND_S + _VERDICT_SLACK_S
        + _ARCHIVE_CEILING_S + _ABSENCE_SLACK_S + _PLAYBACK_CEILING_MS / 1000,
    )
    observer.start()
    try:
        yield observer
    finally:
        observer.close()


def test_a_hung_voice_batch_replaces_the_voice_service_and_my_answer_keeps_its_voice(
    speaking_page: Page,
    supervised_fault_server: str,
    supervised_fault_server_log_path: Path,
    r2_guest_relay: HostStallObserver,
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

    first_pid = int(inference_hello(server)["pid"])
    window_start = log_offset(log_path)
    armed_ns = time.monotonic_ns()
    status, body = stall_the_next_synthesis_batch(
        server, session_id, _RETURN_AFTER_CANCEL_S
    )
    assert status == 200, f"the synthesis stall was not armed: {status} {body}"

    reply_index = page.locator(".msg.assistant").count()
    say_the_sentence(page)
    held = first_record(
        log_path,
        window_start,
        lambda r: armed_batch_boundary(r, session_id) is not None,
        _ANSWER_BUDGET_MS / 1000,
    )
    reached_synthesis = held is not None and armed_batch_boundary(held, session_id) == "synthesis_hold_started"
    if not reached_synthesis:
        prelude = records(log_path, window_start)
        liveness = r2_findings(prelude, evidence=r2_guest_relay.evidence(prelude))
        print_gate_assertion(
            "AC-4", "reached_the_armed_synthesis",
            {"synthesis_stall_started": False, "no_unresponsive": liveness.clear},
            start="arm", end="first decode verdict or synthesis hold",
            measured={"boundary": held, "unresponsive": liveness.misses, "stall_evidence": liveness.evidence},
            witness={"session_id": session_id},
        )
    assert reached_synthesis, (
        f"decode exhausted before the synthesis stimulus: {held}" if held is not None
        else "turn 2 never reached the armed synthesis batch"
    )
    assert held is not None
    turn_two = client_turn_id(page, session_id, 1)
    wedged = first_record(
        log_path,
        window_start,
        lambda r: r.get("event.name") == _WEDGED_EVENT and r.get("operation") == "synthesize",
        _BATCH_BOUND_S + _VERDICT_SLACK_S,
    )
    verdict_seen_at = time.monotonic()
    replaced = first_record(
        log_path,
        window_start,
        lambda r: r.get("event.name") == _REPLACED_EVENT,
        _VERDICT_SLACK_S if wedged is not None else 0.0,
    )
    archived = first_record(
        log_path,
        window_start,
        lambda r: (
            r.get("event.name") == _ARCHIVED_EVENT
            and r.get("turn_id") == turn_two
            and r.get("outcome") == "archived"
            and int(r.get("count") or 0) > 0
        ),
        _ARCHIVE_CEILING_S,
    )
    archived_seen_at = time.monotonic()
    # Closes the absence windows: a degrade or a liveness kill would land by now.
    late_degrade = first_record(
        log_path,
        window_start,
        lambda r: r.get("event.name") == _DEGRADED_EVENT,
        _ABSENCE_SLACK_S,
    )
    second_pid = int(inference_hello(server)["pid"])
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
        record
        for record in window
        if record.get("event.name") == _STALL_EVENT
        and record.get("session_id") == session_id
    ]
    cancelled = [record for record in stall if record.get("outcome") == "cancelled"]
    deadlines = [
        record
        for record in window
        if record.get("event.name") == _DEADLINE_EVENT
        and record.get("session_id") == session_id
    ]
    suspected = [
        record
        for record in window
        if record.get("event.name") == _SUSPECTED_EVENT
        and record.get("turn_id") == turn_two
    ]
    degraded = [
        record for record in window if record.get("event.name") == _DEGRADED_EVENT
    ]
    liveness = r2_findings(window, evidence=r2_guest_relay.evidence(window))
    observed_until_ns = time.monotonic_ns()
    relay = r2_guest_relay.relay(armed_ns)
    watched = r2_guest_relay.coverage(
        armed_ns, observed_until_ns, allowed_gap_s=_RELAY_GAP_S
    )
    unresponsive = liveness.misses
    replaced_all = [
        record for record in window if record.get("event.name") == _REPLACED_EVENT
    ]
    elapsed_ms = float(wedged["duration_ms"]) if wedged is not None else None
    witness: dict[str, object] = {
        "session_id": session_id,
        "turn_one": turn_one,
        "turn_two": turn_two,
        "first_pid": first_pid,
        "return_after_cancel_s": _RETURN_AFTER_CANCEL_S,
        "batch_bound_s": _BATCH_BOUND_S,
    }

    print(f"[hung-batch] arm status={status} body={json.dumps(body)}")
    print(
        "[hung-batch] stall="
        f"{[(r.get('outcome'), r.get('timestamp'), r.get('monotonic_ns')) for r in stall]}"
    )
    print(f"[hung-batch] deadlines={json.dumps(deadlines)}")
    print(f"[hung-batch] wedged={json.dumps(wedged)}")
    print(f"[hung-batch] replaced={json.dumps(replaced_all)}")
    print(f"[hung-batch] suspected={json.dumps(suspected)}")
    print(
        f"[hung-batch] degraded={json.dumps(degraded)} late={json.dumps(late_degrade)}"
    )
    print(f"[hung-batch] unresponsive={json.dumps(unresponsive)}")
    print(f"[hung-batch] guest relay since the arm={json.dumps(relay)}")
    print(f"[hung-batch] guest relay coverage={json.dumps(watched)}")
    print(f"[hung-batch] archived={json.dumps(archived)}")
    print(
        f"[hung-batch] pids {first_pid} -> {second_pid}; archive "
        f"{archived_seen_at - verdict_seen_at:.1f} s after the verdict window "
        f"(ceiling {_ARCHIVE_CEILING_S} s); playback={playback}"
    )
    print(
        "[hung-batch] reddening values: no inference.wedged (HEAD; the mutation), "
        f"or one under {_BATCH_BOUND_S * 1000:.0f} ms; no inference.replaced with "
        "reason wedged; the same service pid; any voice.synthesizer_degraded "
        "(HEAD: turn 2's, at the grace); any inference.unresponsive; turn 2 "
        "unarchived; no playback control"
    )

    # Preconditions: the armed batch was held across its deadline's cancel.
    assert len(cancelled) == 1, f"the held batch never received its cancel: {stall}"
    assert int(held["monotonic_ns"]) < int(cancelled[0]["monotonic_ns"]), stall
    assert deadlines, "turn 2's reply never reached its deadline: no cancel to hold"
    # Positive witnesses for the absences: the window carries the worker's and
    # the supervisor's records.
    assert suspected or degraded, (
        "the worker's own wedge decision left no record in the window"
    )
    assert not watched["failures"], (
        f"the host stall observer failed, so its evidence says nothing: {watched}"
    )
    assert watched["covered"], (
        "the host stall observer did not watch the guest across the window, so "
        f"its empty evidence says nothing about a stall: {watched}"
    )

    print_gate_assertion(
        "AC-4",
        "the_service_judges_its_own_hung_batch",
        {
            "wedged": wedged is not None,
            "at_its_bound": elapsed_ms is not None
            and _BATCH_BOUND_S * 1000
            <= elapsed_ms
            < (_BATCH_BOUND_S + _VERDICT_SLACK_S) * 1000,
            "the_held_batch": wedged is not None
            and wedged.get("operation") == "synthesize"
            and wedged.get("session_id") == session_id,
        },
        start="hold started",
        end=f"+{_BATCH_BOUND_S + _VERDICT_SLACK_S} s",
        measured={"wedged": wedged, "elapsed_ms": elapsed_ms},
        witness=witness,
    )
    assert wedged is not None, (
        f"no inference.wedged within {_BATCH_BOUND_S + _VERDICT_SLACK_S} s of the hold"
    )
    assert elapsed_ms is not None
    assert (
        _BATCH_BOUND_S * 1000 <= elapsed_ms < (_BATCH_BOUND_S + _VERDICT_SLACK_S) * 1000
    ), (
        f"the verdict came {elapsed_ms} ms into the batch, not at its {_BATCH_BOUND_S} s bound"
    )
    assert wedged.get("operation") == "synthesize", wedged
    assert wedged.get("session_id") == session_id, wedged
    print_gate_assertion(
        "AC-4",
        "the_wedged_service_is_replaced",
        {
            "replaced_as_wedged": replaced is not None
            and replaced.get("reason") == "wedged",
            "after_the_verdict": replaced is not None and _at(replaced) >= _at(wedged),
            "new_pid": second_pid != first_pid,
        },
        start="verdict",
        end=f"+{_VERDICT_SLACK_S} s; pid read after the archive window",
        measured={"replaced": replaced, "pids": [first_pid, second_pid]},
        witness=witness,
    )
    assert replaced is not None, "the wedged service was never replaced"
    assert replaced.get("reason") == "wedged", replaced
    assert _at(replaced) >= _at(wedged), (replaced, wedged)
    assert second_pid != first_pid, f"the same service pid {first_pid} answered after"
    print_gate_assertion(
        "AC-4",
        "the_worker_never_degrades_its_voice",
        {"no_synthesizer_degraded": not degraded},
        start="arm",
        end=f"archive + {_ABSENCE_SLACK_S} s",
        measured={"degraded": degraded, "suspected": suspected},
        witness=witness,
    )
    assert not degraded, f"a worker degraded its synthesizer: {degraded}"
    print_gate_assertion(
        "AC-4",
        "the_replacement_is_the_verdicts_not_liveness",
        {"no_unresponsive": liveness.clear},
        start="arm",
        end=f"archive + {_ABSENCE_SLACK_S} s",
        measured={
            "unresponsive": unresponsive, "replaced": replaced_all,
            "stall_evidence": liveness.evidence, "guest_relay": relay,
            "guest_relay_coverage": watched,
        },
        witness=witness,
    )
    assert not unresponsive, (
        f"inference liveness missed/recovered during recovery: {unresponsive}; "
        f"stall evidence: {liveness.evidence}"
    )
    print_gate_assertion(
        "AC-4",
        "the_retried_reply_keeps_its_voice",
        {"reply_audio_archived": archived is not None},
        start="verdict",
        end=f"+{_ARCHIVE_CEILING_S} s",
        measured={
            "archived": archived,
            "after_verdict_s": archived_seen_at - verdict_seen_at,
        },
        witness=witness,
    )
    assert archived is not None, (
        f"turn 2's reply was never archived with its audio within "
        f"{_ARCHIVE_CEILING_S} s of the verdict"
    )
    assert _at(archived) > _at(wedged), "archived before the verdict: not the retry"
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
