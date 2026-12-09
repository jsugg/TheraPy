"""My answer, waiting behind another conversation's slow voice batch, keeps its voice.

**Defect (SW2 R1, design D3).** One inference service synthesizes every
conversation's voice, one batch at a time. A reply's 20 s quiet clock started at
its `TTSStartedFrame` and ran while the reply only waited in that lane behind
another conversation's batch, so a reply that was never slow, only queued, read
as a failed synthesis: `voice.reply_artifact_deadline`, its request cancelled,
the answer retried. The rule: the service reports each job's state, and the
reply's quiet clock runs only while the service runs its batch.

**Topology (real e2e).** `queued_voice_fault_server`: `supervised_fault_server`
(production mode, two conversation workers, the real inference service with
real models under its supervisor) with the service's reply batch bound at 90 s,
and `THERAPY_E2E_STALL_FAULT=1`, whose test-only route has the service hold one
conversation's next live reply batch, after synthesizing it, until the cancel
for it arrives, then return it `_RETURN_AFTER_CANCEL_S` later.

**Stimulus.** One page, one default-account live owner. B's first turn is
answered and archived. Before B2, snapshot the page's server-held recording
ids and arm B's existing post-commit seam and synthesis stall. Speak B2 once,
wait at most30s for any new server-held id, then separately require exactly one.
This Set may be populated by a durable ACK, transcript or history: the witness
identifies accepted work, not literal ACK provenance or timing before STT.

Only then use the shipped `#session-new` switch. B retires with accepted work
while A becomes the sole live conversation. The same page reads B's recognized
turn through the session API and requires it to match the accepted id. A's
channel greeting names A before its first press; arm A's post-commit seam and
speak A1. Real B/A preparation overlaps when available, before the finite lane
hold. Both original peers/turns/worker incarnations remain pinned.

Once both answers are staged, release B. Its gateway-departing pipeline keeps
its active fence, so the existing wire request is still `live_tts`; the carrier
observes that priority and its enqueue after B retirement and stage release.
No priority, API or fault selector changes. After B's real quiet deadline
cancels the held batch, release A into the unchanged queue/phase/quiet-clock
path. The two-live-browser alternative was refuted by the account's one-live
owner invariant; dropping the stale-peer check would hide that construction bug.

**The lever: `_RETURN_AFTER_CANCEL_S` = 35 s.** Releasing prepared A after B's
cancel keeps A queued about 35 s plus normal service work, past the old 20 s
quiet clock and with room under A's unchanged 60 s outer bound. B's held batch
returns no sooner than `_QUEUED_BEHIND_S` after another session queues, so a
formed hold still yields the required >=19 s queue. B is gateway-departing but
its preserved pipeline submits wire priority `live_tts`, checked in the terminal
request record. Both held answers and explicit releases carry worker/peer/turn
witnesses; expiry or a claim lapse fails closed, never automatically VOID.

B's batch is held about 55 s, beyond the shipped 45 s hang setting. This
carrier retains its established 90 s setting; `supervised_fault_server` proves
the shipped setting. The fault's 60 s give-up, 35 s post-cancel hold, 22 s
post-queue hold, 175 s archive ceiling and 3 s absence tail are unchanged.
Preparing A inside the hold was refuted by observed 64 s arrivals after its
60 s cap. The staging repair moves that upstream variability before the hold.

**Observation windows (G-17).** Every record from the offset taken before
arming. B's hold starts only after both real replies are staged and B is
explicitly released; its `started` witness is awaited for at most the answer budget. A's archive: from A's stored turn, at most B's deadline plus the return
plus the answer budget. Absence of A's deadline: from the arm until
`_ABSENCE_SLACK_S` after A's archive is seen (a deadline lands only while a reply
is unarchived; the scheduler looks once a second).
Archive replacement explanations use the archive observer's last-read byte
boundary. A verdict or ended request first seen in the later absence tail
cannot explain away an archive failure already earned.

**Reddening values (G-8), printed before any gated assertion.** HEAD: a
`voice.reply_artifact_deadline` for A's session about 20 s after A's reply
started (A's first request cancelled after ~20 s queued). A precondition that
fails is a hole, never a pass or a red: any `inference.wedged` in the window (the
90 s bound did not take); B's batch not held, cancelled and returned once; no deadline record for B in the window (the deadline instrument's
positive witness); A's first request not enqueued inside B's hold, or queued
under `_QUEUED_AT_LEAST_MS` (then HEAD's clock would not have fired either).
Each is judged by `_unmet_precondition` and ends the run VOID (`void_carrier`),
with the gated conjuncts computed first: one already false that the missing
precondition does not explain is a RED all the same.

**Request identity limit.** Service request logs have a session id but no client
turn id. A is a fresh session with one real user turn and one staged canonical
commit. The matching archived turn, no pre-release A enqueue, live priority,
shared inference instance and exclusion of any third synthesis session bind the
request by this exclusive-session chain. They do not invent a direct request id
to client-turn id field.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import TimeoutError as BrowserTimeout
from playwright.sync_api import expect

from tests.suites.e2e.inference_fault import (
    ANSWER_BUDGET_MS,
    client_turn_id,
    first_record,
    log_offset,
    records,
    say_the_sentence,
    stall_the_next_synthesis_batch,
)
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    OfferLog,
    drive_seam,
    peer_id,
    void_carrier,
    wait_for_held,
)
from tests.utils.gate_marker import print_gate_assertion

if TYPE_CHECKING:
    from playwright.sync_api import Page

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_STALL_EVENT: Final = "inference.synthesis_stall"
_WEDGED_EVENT: Final = "inference.wedged"
_DEADLINE_EVENT: Final = "voice.reply_artifact_deadline"
_ARCHIVED_EVENT: Final = "voice.reply_archived"
_REQUEST_EVENT: Final = "inference.request"

#: The shipped quiet budget and the scheduler's look at it.
_DEADLINE_S: Final = 20.0
#: The unchanged per-attempt outer bound, independent of queued/held pauses.
_ATTEMPT_OUTER_BOUND_S: Final = 60.0
_SCHEDULER_POLL_S: Final = 1.0
#: How long after its cancel B's held batch returns: the lever (module docstring).
_RETURN_AFTER_CANCEL_S: Final = 35.0
#: A's first request must have queued at least this long: HEAD's clock, which
#: counted the queue, fires at 20 s of it (less the scheduler's look).
_QUEUED_AT_LEAST_MS: Final = (_DEADLINE_S - _SCHEDULER_POLL_S) * 1000
#: B's held batch returns no sooner than this after A's request queued behind it:
#: HEAD's clock, which counted the queue, has fired and been looked at by then.
_QUEUED_BEHIND_S: Final = _DEADLINE_S + 2 * _SCHEDULER_POLL_S
_ANSWER_BUDGET_S: Final = ANSWER_BUDGET_MS / 1000
_ARCHIVE_CEILING_S: Final = _DEADLINE_S + _RETURN_AFTER_CANCEL_S + _ANSWER_BUDGET_S
_ABSENCE_SLACK_S: Final = 2 * _SCHEDULER_POLL_S + 1.0
_CONNECT_CEILING_MS: Final = 60_000
_STAGING_SEAM: Final = "hold_after_canonical_commit"
_STAGING_DEADLINE_S: Final = 180.0
_CONTROL_WITNESS_S: Final = 10.0
_ACCEPTANCE_WITHIN_MS: Final = 30_000


def _at(record: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(record["timestamp"]))


def _enqueued_at(request: dict[str, Any]) -> datetime:
    """When the service took the request: its end, less its run and its wait."""
    spent_s = (float(request["duration_ms"]) + float(request["queue_ms"])) / 1000
    return datetime.fromtimestamp(
        _at(request).timestamp() - spent_s, _at(request).tzinfo
    )


@dataclass(frozen=True)
class _Unmet:
    """A precondition that did not hold: what, its evidence, and which gated
    conjuncts its absence accounts for."""

    reason: str
    evidence: Mapping[str, object]
    explains: Mapping[str, str]


_REPLACED_MID_STIMULUS: Final = (
    "the service was replaced mid-stimulus: every request in flight ended with it"
)


def _what_the_replacement_explains(
    wedged: Sequence[Mapping[str, Any]],
    a_deadlines: Sequence[Mapping[str, Any]],
    a_requests: Sequence[Mapping[str, Any]],
    archive_window: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """The gated conjuncts a wedged service accounts for: only what it caused.

    It caused a failure of A's when it ended a request of A's (the service reports
    each job it took down as `inference.request outcome=wedged`) and the failure is
    not earlier than the verdict. A deadline or a cancel of A's from before it was
    earned while the service still stood: that stays a RED.
    """
    wedged_at = min(_at(dict(record)) for record in wedged)
    ended_by_it = [r for r in a_requests if r.get("outcome") == "wedged"]
    if not ended_by_it:
        return {}
    explained: dict[str, str] = {}
    archive_verdicts = [record for record in wedged if record in archive_window]
    if archive_verdicts:
        archive_wedged_at = min(_at(dict(record)) for record in archive_verdicts)
        if any(
            request in archive_window and _at(dict(request)) >= archive_wedged_at
            for request in ended_by_it
        ):
            explained["reply_audio_archived"] = _REPLACED_MID_STIMULUS
    if all(_at(dict(record)) >= wedged_at for record in a_deadlines):
        explained["no_deadline_for_my_answer"] = _REPLACED_MID_STIMULUS
    if all(
        _at(dict(request)) >= wedged_at
        for request in a_requests
        if request.get("outcome") == "cancelled"
    ):
        explained["no_request_cancelled"] = _REPLACED_MID_STIMULUS
    return explained


def _unmet_precondition(
    *,
    wedged: Sequence[Mapping[str, Any]],
    stall: Sequence[Mapping[str, Any]],
    b_deadlines: Sequence[Mapping[str, Any]],
    a_first: Mapping[str, Any] | None,
    a_deadlines: Sequence[Mapping[str, Any]],
    a_requests: Sequence[Mapping[str, Any]],
    archive_window: Sequence[Mapping[str, Any]],
) -> _Unmet | None:
    """The first precondition the window's records do not meet, or None.

    The server kept the 90 s bound (no verdict ended B's hold), B's batch held the
    voice once (started, cancelled, ended, in that order), deadlines are captured
    in the window (B's own), and A's reply queued behind B's batch, inside its
    hold, for at least `_QUEUED_AT_LEAST_MS`.
    """
    if wedged:
        return _Unmet(
            "the service was judged wedged: the 90 s bound did not take",
            {
                "wedged": list(wedged),
                "archive_replacement_witnesses": [
                    dict(record)
                    for record in archive_window
                    if record in wedged
                    or (record in a_requests and record.get("outcome") == "wedged")
                ],
            },
            _what_the_replacement_explains(
                wedged, a_deadlines, a_requests, archive_window
            ),
        )
    witnessed = {
        outcome: [record for record in stall if record.get("outcome") == outcome]
        for outcome in ("started", "cancelled", "queued_behind", "ended")
    }
    for outcome, found in witnessed.items():
        if len(found) != 1:
            return _Unmet(
                f"B's held batch was not {outcome} once",
                {"stall": list(stall)},
                {},
            )
    started, cancelled, queued_behind, ended = (
        witnessed[outcome][0]
        for outcome in ("started", "cancelled", "queued_behind", "ended")
    )
    if not (
        int(started["monotonic_ns"])
        < int(cancelled["monotonic_ns"])
        < int(ended["monotonic_ns"])
    ):
        return _Unmet(
            "the cancel did not find B's batch executing", {"stall": list(stall)}, {}
        )
    if not (
        int(started["monotonic_ns"])
        < int(queued_behind["monotonic_ns"])
        < int(ended["monotonic_ns"])
    ):
        return _Unmet(
            "no other conversation's request queued inside B's hold",
            {"stall": list(stall)},
            {},
        )
    if not b_deadlines:
        # Positive witness for the absence judged after: deadlines are captured.
        return _Unmet(
            "B's own deadline never fired: its batch was never cancelled",
            {"stall": list(stall)},
            {},
        )
    if a_first is None:
        return _Unmet(
            "A's reply never reached the inference service",
            {"stall": list(stall)},
            {},
        )
    a_enqueued = _enqueued_at(dict(a_first))
    if not _at(dict(started)) < a_enqueued < _at(dict(ended)):
        return _Unmet(
            "A's reply did not reach the lane while B's batch held it",
            {
                "a_enqueued": a_enqueued.isoformat(),
                "b_held": [started["timestamp"], ended["timestamp"]],
            },
            {},
        )
    if float(a_first["queue_ms"]) < _QUEUED_AT_LEAST_MS:
        return _Unmet(
            f"A's reply queued {a_first['queue_ms']} ms, under {_QUEUED_AT_LEAST_MS} "
            "ms: too short for HEAD's clock to have fired either",
            {"a_first": dict(a_first), "queued_at_least_ms": _QUEUED_AT_LEAST_MS},
            {},
        )
    return None


def _void_on(
    unmet: _Unmet | None, pending: Mapping[str, bool], witness: Mapping[str, object]
) -> None:
    """End the run VOID on an unmet precondition: no product claim was judged.

    `pending` is every gated conjunct, computed before this; one already false that
    the precondition does not explain makes the run a RED (`void_carrier`).
    """
    if unmet is None:
        return
    void_carrier(
        unmet.reason,
        {**unmet.evidence, **witness},
        pending=pending,
        explains={
            name: why for name, why in unmet.explains.items() if not pending[name]
        },
    )


def _start_a_conversation(page: Page) -> None:
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )


def _open_session(page: Page, other_than: str | None) -> str:
    """The conversation named by the channel greeting, even before its first turn."""
    page.wait_for_function(
        "(other) => typeof openSessionId === 'string' && openSessionId.length > 0"
        " && openSessionId !== other",
        arg=other_than,
        timeout=ANSWER_BUDGET_MS,
    )
    return str(page.evaluate("() => openSessionId"))


def _accepted_audio_turns(page: Page) -> set[str]:
    """Ids the page knows the server holds, from ACK, transcript or history.

    The Set is not an ACK-only instrument and says nothing about STT timing.
    """
    value: object = page.evaluate("() => Array.from(serverHeldAudioTurns)")
    assert isinstance(value, list), f"server-held audio ids were not a list: {value}"
    ids = cast("list[object]", value)
    assert all(isinstance(item, str) and item for item in ids), value
    return {cast("str", item) for item in ids}


def _new_accepted_audio_turn(page: Page, before: set[str]) -> str:
    # Wait for any new id, then judge cardinality separately. A duplicate is a
    # failure now, rather than a predicate that waits for it to disappear.
    try:
        page.wait_for_function(
            "(before) => [...serverHeldAudioTurns].some((id) => !before.includes(id))",
            arg=sorted(before),
            timeout=_ACCEPTANCE_WITHIN_MS,
        )
    except BrowserTimeout:
        raise AssertionError(
            "B's recording had no new server-held acceptance within30s: "
            + json.dumps(
                {"before": sorted(before), "after": sorted(_accepted_audio_turns(page))}
            )
        ) from None
    newly_accepted = _accepted_audio_turns(page) - before
    print(
        "[behind-slow-voice] server-held-acceptance="
        + json.dumps({"before": sorted(before), "new": sorted(newly_accepted)}),
        flush=True,
    )
    assert len(newly_accepted) == 1, (
        f"one B recording gained {len(newly_accepted)} server-held ids: {newly_accepted}"
    )
    return newly_accepted.pop()


def _record_ids(record: Mapping[str, Any], field: str) -> set[str]:
    value = record.get(field)
    if isinstance(value, str):
        return set(value.split(",")) if value else set()
    if isinstance(value, (list, tuple)):
        return {str(item) for item in cast("Sequence[object]", value)}
    return set()


@dataclass(frozen=True)
class _StagedReply:
    session: str
    turn: str
    peer: str
    held: Mapping[str, Any]


def _staged_reply(
    log_path: Path, since: int, session: str, turn: str, peer: str
) -> _StagedReply:
    held = wait_for_held(
        log_path,
        since,
        _STAGING_SEAM,
        within_s=_ANSWER_BUDGET_S,
        session_id=session,
        pc_id=peer,
        accept=lambda record: _record_ids(record, "turn_ids") == {turn},
    )
    print(f"[behind-slow-voice] staged={json.dumps(held)}", flush=True)
    assert held is not None, (
        f"the real answer for {turn} never reached its staging seam"
    )
    assert held.get("incarnation"), f"the staging witness has no incarnation: {held}"
    assert held.get("service.instance.id"), (
        f"the staging witness has no worker identity: {held}"
    )
    held_pid = held.get("pid")
    assert isinstance(held_pid, int), held
    assert held_pid > 1, held
    return _StagedReply(session, turn, peer, held)


def _release_staged_reply(
    server: str, log_path: Path, staged: _StagedReply
) -> dict[str, Any]:
    since = log_offset(log_path)
    reply = drive_seam(server, _STAGING_SEAM, "release", session_id=staged.session)
    print(f"[behind-slow-voice] release={json.dumps(reply)}", flush=True)
    assert reply.get("outcome") == "released", reply
    assert reply.get("held") == [staged.peer], (
        f"the release did not let go of exactly the staged peer: {reply}"
    )
    # Release logs carry no session id. Bind this one to the held worker's
    # incarnation and the peer returned by the explicit session-keyed route.
    released = first_record(
        log_path,
        since,
        lambda record: (
            record.get("event.name") == "test_seam"
            and record.get("operation") == _STAGING_SEAM
            and record.get("outcome") == "released"
            and record.get("incarnation") == staged.held["incarnation"]
            and record.get("service.instance.id") == staged.held["service.instance.id"]
            and record.get("count") == 1
        ),
        _CONTROL_WITNESS_S,
    )
    assert released is not None, (
        f"no explicit worker release witnessed for {staged.turn}"
    )
    return released


def _staging_issues(
    window: Sequence[Mapping[str, Any]],
    *,
    a: _StagedReply,
    b: _StagedReply,
    a_released: Mapping[str, Any],
    b_released: Mapping[str, Any],
    b_started: Mapping[str, Any],
    b_cancelled: Mapping[str, Any],
    a_requests: Sequence[Mapping[str, Any]],
    accepted_b_turn: str,
    post_acceptance_window: Sequence[Mapping[str, Any]],
    post_acceptance_offer_urls: Sequence[str],
) -> list[str]:
    """Passive construction checks, judged after the complete carrier window.

    These fail closed as assertions. They never grant a VOID or explain away an
    already false product conjunct. Request-to-turn identity is inferred from
    the exclusive A session and its single canonical commit, not a service field.
    """
    issues: list[str] = []
    if accepted_b_turn != b.turn:
        issues.append("B's stored turn did not match its server-held acceptance")
    for staged, released in ((a, a_released), (b, b_released)):
        held = staged.held
        if (
            held.get("session_id") != staged.session
            or held.get("pc_id") != staged.peer
            or _record_ids(held, "turn_ids") != {staged.turn}
        ):
            issues.append(f"staged identity mismatch for {staged.turn}")
        commits = [
            record
            for record in window
            if record.get("event.name") == "voice.reply_committed"
            and record.get("session_id") == staged.session
        ]
        if (
            len(commits) != 1
            or commits[0].get("turn_id") != staged.turn
            or commits[0].get("pc_id") != staged.peer
            or commits[0].get("service.instance.id") != held.get("service.instance.id")
            or _at(dict(commits[0])) > _at(dict(held))
        ):
            issues.append(f"canonical commit chain mismatch for {staged.turn}")
        if not _at(dict(held)) <= _at(dict(released)):
            issues.append(f"release preceded held reply for {staged.turn}")
        if (
            released.get("outcome") != "released"
            or released.get("incarnation") != held.get("incarnation")
            or released.get("service.instance.id") != held.get("service.instance.id")
            or released.get("count") != 1
        ):
            issues.append(f"explicit release identity mismatch for {staged.turn}")
    if not (
        _at(dict(a.held)) <= _at(dict(b_started))
        and _at(dict(b.held)) <= _at(dict(b_started))
        and _at(dict(b_released))
        <= _at(dict(b_started))
        < _at(dict(b_cancelled))
        <= _at(dict(a_released))
    ):
        issues.append(
            "A was not released after both replies were staged and B was cancelled"
        )
    if (
        b_started.get("session_id") != b.session
        or b_cancelled.get("session_id") != b.session
        or b_cancelled.get("service.instance.id")
        != b_started.get("service.instance.id")
    ):
        issues.append("the held/cancelled batch belonged to another session")
    departures = [
        record
        for record in post_acceptance_window
        if record.get("event.name") == "voice.retirement"
        and record.get("pc_id") == b.peer
        and record.get("session_id") == b.session
        and record.get("outcome") in {"departure_pending", "departure_deliver"}
        and isinstance(record.get("count"), int)
        and cast("int", record["count"]) >= 1
        and _at(dict(record)) <= _at(dict(b_started))
    ]
    if not departures:
        issues.append(
            "B's accepted work had no preserving retirement of its original peer"
        )
    promotions = [
        record
        for record in post_acceptance_window
        if record.get("event.name") == "voice.peer_promotion"
        and record.get("operation") == "promoted"
        and record.get("outcome") == "success"
        and record.get("pc_id") == a.peer
    ]
    if not promotions:
        issues.append("A's current peer had no positive promotion witness")
    if any(
        record.get("event.name") == "voice.retirement" and record.get("pc_id") == a.peer
        for record in post_acceptance_window
    ):
        issues.append("A's staged peer was retired after the handoff")
    if any(
        b.session in parse_qs(urlsplit(url).query).get("session", [])
        for url in post_acceptance_offer_urls
    ):
        issues.append("the page reoffered the retired B session after the handoff")
    if not any(
        "1" in parse_qs(urlsplit(url).query).get("new_session", [])
        for url in post_acceptance_offer_urls
    ):
        issues.append("A's handoff had no captured new-session offer")
    b_requests = sorted(
        (
            record
            for record in window
            if record.get("event.name") == _REQUEST_EVENT
            and record.get("operation") == "synthesize"
            and record.get("session_id") == b.session
        ),
        key=lambda record: _enqueued_at(dict(record)),
    )
    if not b_requests or (
        b_requests[0].get("priority") != "live_tts"
        or b_requests[0].get("service.instance.id")
        != b_started.get("service.instance.id")
        or _enqueued_at(dict(b_requests[0])) > _at(dict(b_started))
        or not departures
        or _enqueued_at(dict(b_requests[0])) <= _at(dict(departures[0]))
        or _enqueued_at(dict(b_requests[0])) < _at(dict(b_released))
    ):
        issues.append(
            "B's first request was not live synthesis after retirement and release"
        )
    first_batch_ends = [
        record
        for record in window
        if record.get("event.name") == _STALL_EVENT
        and record.get("session_id") == b.session
        and record.get("service.instance.id") == b_started.get("service.instance.id")
        and record.get("outcome") == "ended"
    ]
    quiet_deadlines: list[Mapping[str, Any]] = []
    for record in window:
        if (
            record.get("event.name") != _DEADLINE_EVENT
            or record.get("session_id") != b.session
            or record.get("service.instance.id") != b.held.get("service.instance.id")
            or not b_requests
            or len(first_batch_ends) != 1
        ):
            continue
        quiet, waited = record.get("duration_ms"), record.get("waited_total_ms")
        if (
            isinstance(quiet, (int, float))
            and not isinstance(quiet, bool)
            and isinstance(waited, (int, float))
            and not isinstance(waited, bool)
            and math.isfinite(quiet)
            and math.isfinite(waited)
            and quiet >= _DEADLINE_S * 1000
            and waited >= 0
            and quiet + waited < _ATTEMPT_OUTER_BOUND_S * 1000
            and _enqueued_at(dict(b_requests[0]))
            <= _at(dict(record))
            <= _at(dict(first_batch_ends[0]))
        ):
            quiet_deadlines.append(record)
    if not quiet_deadlines:
        issues.append("B's first batch had no bounded quiet-deadline witness")
    for record in window:
        event = record.get("event.name")
        if (
            event == "test_seam"
            and record.get("operation") == _STAGING_SEAM
            and record.get("incarnation")
            in {a.held.get("incarnation"), b.held.get("incarnation")}
            and record.get("outcome")
            in {
                "released_by_timeout",
                "released_by_disable",
                "released_on_close",
                "cancelled",
            }
        ):
            issues.append(f"staging ended without explicit release: {dict(record)}")
        if event in {"voice.claim_hold_lapsed", "voice.reply_hold_lapsed"} and any(
            record.get("service.instance.id") == staged.held.get("service.instance.id")
            and (
                record.get("session_id") == staged.session
                or staged.turn in _record_ids(record, "turn_ids")
                or record.get("turn_id") == staged.turn
            )
            for staged in (a, b)
        ):
            issues.append(f"staged claim lapsed: {dict(record)}")
        if (
            event == _REQUEST_EVENT
            and record.get("operation") == "synthesize"
            and (
                record.get("session_id") not in {a.session, b.session}
                or record.get("service.instance.id")
                != b_started.get("service.instance.id")
            )
        ):
            issues.append(
                f"another session or service entered the synthesis window: {dict(record)}"
            )
    for request in a_requests:
        if _enqueued_at(dict(request)) < _at(dict(a_released)):
            issues.append("A synthesis enqueued before its explicit release")
    if a_requests and (
        a_requests[0].get("priority") != "live_tts"
        or a_requests[0].get("service.instance.id")
        != b_started.get("service.instance.id")
    ):
        issues.append("A's first request was not live synthesis in B's service")
    return issues


def test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice(
    speaking_page: Page,
    queued_voice_fault_server: str,
    queued_voice_fault_server_log_path: Path,
) -> None:
    page = speaking_page
    server = queued_voice_fault_server
    log_path = queued_voice_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"
    offers = OfferLog.watch(page)
    page.goto(f"{server}/")

    # Conversation B, turn 1: named, answered and archived, so the armed batch
    # can only be its turn 2's.
    _start_a_conversation(page)
    b_turn_one_start = log_offset(log_path)
    say_the_sentence(page)
    b_session = _open_session(page, None)
    b_turn_one = client_turn_id(page, b_session, 0)
    b_turn_one_archived = first_record(
        log_path,
        b_turn_one_start,
        lambda r: (
            r.get("event.name") == _ARCHIVED_EVENT and r.get("turn_id") == b_turn_one
        ),
        _ANSWER_BUDGET_S,
    )
    assert b_turn_one_archived is not None, (
        "B's turn 1 reply never finished, so the armed batch could be its own"
    )

    b_peer = peer_id(page)
    accepted_before_b = _accepted_audio_turns(page)
    a_session: str | None = None
    window_start = log_offset(log_path)
    cleanup_errors: list[dict[str, str]] = []
    cleanup = CleanupReleases(server)
    staging: dict[str, object] = {"b_session": b_session}
    armed_sessions = [b_session]
    handoff_offer_start: int | None = None
    try:
        armed = drive_seam(
            server,
            _STAGING_SEAM,
            "arm",
            session_id=b_session,
            deadline_s=_STAGING_DEADLINE_S,
        )
        print(f"[behind-slow-voice] arm-stage={json.dumps(armed)}", flush=True)
        assert armed.get("outcome") == "armed", armed
        status, body = stall_the_next_synthesis_batch(
            server, b_session, _RETURN_AFTER_CANCEL_S, queued_behind_s=_QUEUED_BEHIND_S
        )
        assert status == 200, f"the synthesis stall was not armed: {status} {body}"

        say_the_sentence(page)
        b_accepted_turn = _new_accepted_audio_turn(page, accepted_before_b)
        acceptance_read_byte = log_offset(log_path)
        handoff_offer_start = len(offers.urls)
        staging.update(
            b_server_held_turn=b_accepted_turn,
            acceptance_read_byte=acceptance_read_byte,
            acceptance_read_at_monotonic=monotonic(),
            acceptance_provenance="serverHeldAudioTurns may be populated by durable ACK, transcript or history; no before-STT claim",
        )
        # The shipped switch retires B only after the page has evidence that the
        # server holds its recording. No second page reoffers the old session.
        _start_a_conversation(page)
        a_session = _open_session(page, b_session)
        a_peer = peer_id(page)
        assert a_session != b_session
        assert a_peer != b_peer
        staging.update(a_session=a_session, a_peer=a_peer, b_peer=b_peer)
        armed_sessions.append(a_session)
        armed = drive_seam(
            server,
            _STAGING_SEAM,
            "arm",
            session_id=a_session,
            deadline_s=_STAGING_DEADLINE_S,
        )
        print(f"[behind-slow-voice] arm-stage={json.dumps(armed)}", flush=True)
        assert armed.get("outcome") == "armed", armed
        say_the_sentence(page)
        a_turn = client_turn_id(page, a_session, 0)
        a_stored_read_at = monotonic()
        a_archive_deadline = a_stored_read_at + _ARCHIVE_CEILING_S
        staging["a_stored_read_at_monotonic"] = a_stored_read_at
        staging["a_archive_deadline_monotonic"] = a_archive_deadline
        b_turn_two = client_turn_id(page, b_session, 1)
        staging["b_stored_turn"] = b_turn_two
        assert b_turn_two == b_accepted_turn, (
            f"B's stored turn {b_turn_two} differs from accepted recording {b_accepted_turn}"
        )
        b_staged = _staged_reply(log_path, window_start, b_session, b_turn_two, b_peer)
        a_staged = _staged_reply(log_path, window_start, a_session, a_turn, a_peer)
        staging.update(a_held=dict(a_staged.held), b_held=dict(b_staged.held))
        b_released = _release_staged_reply(server, log_path, b_staged)
        staging["b_released"] = b_released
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
        assert b_held is not None, "B's real reply batch never reached synthesis"
        staging["b_started"] = b_held
        # B is already gateway-departing. Its preserved active fence keeps the
        # existing wire priority live_tts; no scheduler/fault selector is changed.
        b_cancelled = first_record(
            log_path,
            window_start,
            lambda r: (
                r.get("event.name") == _STALL_EVENT
                and r.get("session_id") == b_session
                and r.get("outcome") == "cancelled"
            ),
            _ANSWER_BUDGET_S,
        )
        assert b_cancelled is not None, (
            "B's real quiet deadline never cancelled its batch"
        )
        staging["b_cancelled"] = b_cancelled
        # A now waits about the 35 s post-cancel hold, leaving room under its
        # unchanged 60 s outer bound. The queue/phase/quiet-clock path is ungated.
        a_released = _release_staged_reply(server, log_path, a_staged)
        staging["a_released"] = a_released
        archive_remaining_s = a_archive_deadline - monotonic()
        staging["archive_remaining_s"] = archive_remaining_s
        assert archive_remaining_s > 0, (
            "A's archive budget expired during staging: " + json.dumps(staging)
        )
        archive_closed: list[int] = []
        a_archived = first_record(
            log_path,
            window_start,
            lambda r: (
                r.get("event.name") == _ARCHIVED_EVENT
                and r.get("turn_id") == a_turn
                and r.get("outcome") == "archived"
                and int(r.get("count") or 0) > 0
            ),
            archive_remaining_s,
            on_close=archive_closed.append,
            absolute_deadline=a_archive_deadline,
        )
        assert len(archive_closed) == 1, "archive read window did not close once"
        # Closes the absence window: a deadline for A lands only before its archive.
        late_deadline = first_record(
            log_path,
            window_start,
            lambda r: (
                r.get("event.name") == _DEADLINE_EVENT
                and r.get("session_id") == a_session
            ),
            _ABSENCE_SLACK_S,
        )

        observed_to = log_offset(log_path)
        window = records(log_path, window_start, observed_to)
        staging["construction_observed_to_byte"] = observed_to
        archive_window = records(log_path, window_start, archive_closed[0])
        stall = [
            record
            for record in window
            if record.get("event.name") == _STALL_EVENT
            and record.get("session_id") == b_session
        ]
        b_deadlines = [
            record
            for record in window
            if record.get("event.name") == _DEADLINE_EVENT
            and record.get("session_id") == b_session
        ]
        a_deadlines = [
            record
            for record in window
            if record.get("event.name") == _DEADLINE_EVENT
            and record.get("session_id") == a_session
        ]
        a_requests = sorted(
            (
                record
                for record in window
                if record.get("event.name") == _REQUEST_EVENT
                and record.get("operation") == "synthesize"
                and record.get("session_id") == a_session
            ),
            key=_enqueued_at,
        )
        a_first = a_requests[0] if a_requests else None
        wedged = [
            record for record in window if record.get("event.name") == _WEDGED_EVENT
        ]
        witness: dict[str, object] = {
            "b_session": b_session,
            "a_session": a_session,
            "a_turn": a_turn,
            "return_after_cancel_s": _RETURN_AFTER_CANCEL_S,
            "queued_behind_s": _QUEUED_BEHIND_S,
            "archive_window_start_byte": window_start,
            "archive_window_end_byte": archive_closed[0],
        }

        print(f"[behind-slow-voice] arm status={status} body={json.dumps(body)}")
        print(
            "[behind-slow-voice] b stall="
            f"{[(r.get('outcome'), r.get('timestamp'), r.get('monotonic_ns')) for r in stall]}"
        )
        print(f"[behind-slow-voice] b deadlines={json.dumps(b_deadlines)}")
        print(f"[behind-slow-voice] a requests={json.dumps(a_requests)[:2000]}")
        print(f"[behind-slow-voice] a deadlines={json.dumps(a_deadlines)}")
        print(f"[behind-slow-voice] a archived={json.dumps(a_archived)}")
        print(f"[behind-slow-voice] wedged={json.dumps(wedged)}")
        print(
            "[behind-slow-voice] reddening values: any A deadline record (HEAD: one "
            "~20 s after A's reply started, outcome retrying); A unarchived; any A "
            "request cancelled"
        )

        if a_first is not None:
            print(
                f"[behind-slow-voice] a first request enqueued "
                f"{_enqueued_at(a_first).isoformat()} queue_ms={a_first['queue_ms']} "
                f"policy_hold_ms={a_first.get('policy_hold_ms')} outcome={a_first['outcome']}"
            )
        cancelled_requests = [
            request for request in a_requests if request.get("outcome") == "cancelled"
        ]
        unmet = _unmet_precondition(
            wedged=wedged,
            stall=stall,
            b_deadlines=b_deadlines,
            a_first=a_first,
            a_deadlines=a_deadlines,
            a_requests=a_requests,
            archive_window=archive_window,
        )
        construction_issues = _staging_issues(
            window,
            a=a_staged,
            b=b_staged,
            a_released=a_released,
            b_released=b_released,
            b_started=b_held,
            b_cancelled=b_cancelled,
            a_requests=a_requests,
            accepted_b_turn=b_accepted_turn,
            post_acceptance_window=records(log_path, acceptance_read_byte, observed_to),
            post_acceptance_offer_urls=offers.urls[handoff_offer_start:],
        )
        staging["post_acceptance_offer_urls"] = offers.urls[handoff_offer_start:]
        print(
            "[behind-slow-voice] construction="
            + json.dumps(
                {
                    "issues": construction_issues,
                    "pending": {
                        "no_deadline_for_my_answer": not a_deadlines,
                        "reply_audio_archived": a_archived is not None,
                        "no_request_cancelled": not cancelled_requests,
                    },
                    "request_turn_identity": "exclusive A session, single staged canonical commit and matching archive; service request has no turn id",
                }
            ),
            flush=True,
        )
        assert not construction_issues, construction_issues
        _void_on(
            unmet,
            {
                "no_deadline_for_my_answer": not a_deadlines,
                "reply_audio_archived": a_archived is not None,
                "no_request_cancelled": not cancelled_requests,
            },
            witness,
        )
        assert a_first is not None  # `_unmet_precondition` voided otherwise

        print_gate_assertion(
            "AC-4",
            "a_queued_answer_spends_none_of_its_quiet_budget",
            {"no_deadline_for_my_answer": not a_deadlines},
            start="arm",
            end=f"A archived + {_ABSENCE_SLACK_S} s",
            measured={
                "a_deadlines": a_deadlines,
                "late_deadline": late_deadline,
                "a_first_queue_ms": a_first["queue_ms"],
                "a_first_policy_hold_ms": a_first.get("policy_hold_ms"),
            },
            witness=witness,
        )
        assert not a_deadlines, (
            f"my answer, only queued behind another conversation's batch, was expired "
            f"as a failed synthesis: {a_deadlines}"
        )
        print_gate_assertion(
            "AC-4",
            "my_answer_is_archived_with_its_voice",
            {"reply_audio_archived": a_archived is not None},
            start="A's turn stored",
            end=f"+{_ARCHIVE_CEILING_S} s",
            measured={"a_archived": a_archived},
            witness=witness,
        )
        assert a_archived is not None, (
            f"my answer was never archived with its audio within {_ARCHIVE_CEILING_S} s"
        )
        print_gate_assertion(
            "AC-4",
            "my_answer_is_spoken_on_its_first_attempt",
            {"no_request_cancelled": not cancelled_requests},
            start="arm",
            end="A archived",
            measured={
                "outcomes": [request.get("outcome") for request in a_requests],
            },
            witness=witness,
        )
        assert not cancelled_requests, (
            f"my answer's synthesis was cancelled and retried: {cancelled_requests}"
        )
    finally:
        # Disposal comes before optional diagnostics. Neither a failed log read
        # nor one release failure may prevent the other session's release.
        for session in reversed(armed_sessions):
            try:
                cleanup_reply = cleanup.release(_STAGING_SEAM, session_id=session)
                if cleanup_reply.get("outcome") not in {"released", "not_armed"}:
                    cleanup_errors.append(
                        {"session": session, "reply": json.dumps(cleanup_reply)}
                    )
            except Exception as error:
                cleanup_errors.append({"session": session, "error": repr(error)})
        diagnostics: list[dict[str, Any]] = []
        try:
            diagnostics = [
                record
                for record in records(log_path, window_start)
                if record.get("event.name")
                in {
                    "test_seam",
                    "voice.reply_committed",
                    "voice.claim_hold_lapsed",
                    "voice.reply_hold_lapsed",
                    "voice.owner_left",
                    "voice.retirement",
                    "voice.peer_promotion",
                    _STALL_EVENT,
                }
            ]
        except Exception as error:
            cleanup_errors.append({"diagnostic_error": repr(error)})
        staging["offer_urls"] = offers.urls
        if handoff_offer_start is not None:
            staging["post_acceptance_offer_urls"] = offers.urls[handoff_offer_start:]
        print(f"[behind-slow-voice] staging={json.dumps(staging)}", flush=True)
        print(
            f"[behind-slow-voice] staging-records={json.dumps(diagnostics)}", flush=True
        )
        print(
            f"[behind-slow-voice] cleanup-errors={json.dumps(cleanup_errors)}",
            flush=True,
        )
    assert not cleanup_errors, f"staging cleanup failed: {cleanup_errors}"
    cleanup.judge()
