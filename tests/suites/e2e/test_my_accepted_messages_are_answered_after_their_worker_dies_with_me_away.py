"""My accepted messages are answered after their worker dies, with me away from the app.

C3 Part 5 (AC-7, AC-8, AC-10; spec C2 R33.1-2, R34). Durably accepted is answered:
when the worker hosting my conversation dies with my messages accepted and nobody comes
back for them, main has a surviving worker run a recovery job, the conversation's own
pipeline with no peer, which takes my messages up from the store in their order,
answers each once in my conversation, and lands the answers for main to push. It
holds no lane and takes no peer, so my newer conversation in the other worker stays
live beside it.

I record U1 and U2 in conversation A, both durably accepted, with U1 held at the case's
boundary (a `test_seam held` naming U1, A, the process's incarnation and pid):

- `during_decode`: claimed, its decode not yet begun (`hold_before_decode`): no words
  are stored, and recovery decodes it again from its durable recording.
- `after_recognition`: its words stored, its reply not begun (`hold_after_recognition`):
  recovery answers the stored words and decodes nothing of U1 again.
- `before_reply_commit`: its reply written, not yet stored (`hold_before_canonical_commit`):
  recovery may generate it again. The recovery job reaches the same boundary in its own
  worker and that worker is killed too: another incarnation's job finishes the work.

Then my page goes silent (its offers and hang-ups fail, as with no network) and hidden,
so it can neither reconnect nor say it left, and in the first two cases I open a new
conversation C on a second page: the canary, live in the other worker. The worker
holding U1 is killed (SIGKILL through the container) and the seam let go everywhere
alive (in the last case only after the second kill).

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). U1's barrier was reached in a
worker; U2 was durably accepted; the canary went live in the other worker; in the last
case the first job reached the barrier too, in a worker that is not A's. No seam
`released_by_timeout`, and the dying process never let its barrier go before its kill.

**Observation window (G-17).** After seam release, A's second stored answer (<= 240 s),
every server record in it; the page is never brought back.
- `recovery_started_promptly`: a recovery job for A started within 30 s of the kill.
  Reddening value: none, or one only after U1's claim lease (300 s) ran out.
- `each_answered_once_in_order`: A holds 2 user turns (U1, U2) and 2 answers;
  `voice.reply_committed` names U1 before U2, each once. Reddening value: one answer,
  three, or U2's committed first.
- `nothing_elsewhere`: the canary's conversation holds neither message nor an answer.
- `recognition_not_decoded_again` (`after_recognition`): no `voice.decode_started` for
  U1 after the kill, and one for U2 (the positive witness). Reddening value: a decode
  of U1.
- `canary_still_live` (first two): the canary's page holds the peer it held before the
  kill and says `listening`, and no retirement names that peer.
- `another_incarnation_finished` (`before_reply_commit`): the job after the second kill
  ran in an incarnation that is neither A's nor the first job's, and the answers came.

**RED at `fe26980`:** nothing takes the turns up without a pipeline (`no pipeline means
no running intake scheduler`): no job, no answer in the window. **Mutation (G-14):**
main never starts a recovery job (`SessionRecoveries.serve`) -> `recovery_started_promptly`
RED.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import CDPSession, Page

from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    PageSilence,
    SeamName,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    observe_stored_answers,
    peer_id,
    say_one_turn,
    void_carrier,
    wait_for_held,
    wait_until_accepted,
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_recording_survives_a_worker_killed_around_its_durable_ack import (
    _session,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.r2_evidence import r2_findings
from therapy.voice.lifecycle_seams import SEAM_DEADLINES_S
from therapy.voice.recovery_policy import delegated_recording_observation_s

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: U1 spoken, released, accepted and carried to its boundary on a shared box.
_HELD_WITHIN_S: Final = 120.0
#: The first job reaches the same boundary: a release, a store read, a real decode
#: and the model's whole answer.
_JOB_HELD_WITHIN_S: Final = reply_observation_s()
#: AC-5's bound: recovery has begun well inside the time my message was promised.
_STARTS_WITHIN_S: Final = 30.0
#: Two real decodes and two answers of the capped model, after a respawn at worst.
_ANSWERED_WITHIN_S: Final = 240.0
_AC: Final = "C3-part5"
_CLAIM: Final = "my-accepted-messages-are-answered-after-their-worker-dies-with-me-away"


@dataclass(frozen=True, slots=True)
class _Case:
    seam: SeamName
    #: A canary conversation lives in the other worker throughout.
    canary: bool
    #: The recovery job is held at the same boundary and its worker killed too.
    kill_the_job: bool


_CASES: Final[dict[str, _Case]] = {
    "during_decode": _Case("hold_before_decode", canary=True, kill_the_job=False),
    "after_recognition": _Case(
        "hold_after_recognition", canary=True, kill_the_job=False
    ),
    "before_reply_commit": _Case(
        "hold_before_canonical_commit", canary=False, kill_the_job=True
    ),
}


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _rows(payload: Mapping[str, object], key: str) -> list[Mapping[str, object]]:
    rows = payload.get(key)
    return cast("list[Mapping[str, object]]", rows if isinstance(rows, list) else [])


def _user_turns_of(payload: Mapping[str, object], turn_id: str) -> int:
    return sum(
        row.get("role") == "user" and row.get("client_turn_id") == turn_id
        for row in _rows(payload, "turns")
    )


def _answers(payload: Mapping[str, object]) -> int:
    return sum(row.get("role") == "assistant" for row in _rows(payload, "turns"))


def _jobs(window: list[dict[str, Any]], session: str) -> list[dict[str, Any]]:
    return _named(
        window,
        **{
            "event.name": "voice.recovery",
            "operation": "job",
            "outcome": "started",
            "session_id": session,
        },
    )


def _wall_ms(record: Mapping[str, object]) -> float:
    """A record's own timestamp, in ms since the epoch (`2026-…T…Z`)."""
    from datetime import datetime

    stamp = cast(str, record["timestamp"]).replace("Z", "+00:00")
    return datetime.fromisoformat(stamp).timestamp() * 1000


@pytest.mark.parametrize("case", list(_CASES))
def test_my_accepted_messages_are_answered_after_their_worker_dies_with_me_away(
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
    silence = PageSilence.install(page)
    open_empty_conversation(page, server)
    session_a = current_session_id(page)
    start_offset = log.stat().st_size
    witness: dict[str, object] = {"server": server, "session_a": session_a}
    visibility: CDPSession | None = None
    canary: Page | None = None
    canary_peer: str | None = None
    session_c: str | None = None
    job_held: dict[str, Any] | None = None
    drive_seam(
        server, spec.seam, "arm", session_id=session_a,
        deadline_s=SEAM_DEADLINES_S[spec.seam],
    )
    released = False
    try:
        # Back to back, so U2 is never a barge-in on U1's reply in flight: it is
        # spoken while U1 is still being decoded, and waits its turn in the store.
        first = say_one_turn(page)
        second = say_one_turn(page)
        witness.update(u1=first, u2=second)
        wait_until_accepted(page, first)
        wait_until_accepted(page, second)
        held = wait_for_held(
            log,
            start_offset,
            spec.seam,
            within_s=(
                _HELD_WITHIN_S if spec.seam == "hold_before_decode"
                else delegated_recording_observation_s(recover=False)
                if spec.seam == "hold_after_recognition"
                else reply_observation_s(recover=False)
            ),
            turn_id=first,
            session_id=session_a,
        )
        if held is None or not held.get("incarnation"):
            void_carrier(
                f"{case}: U1 never reached its boundary in a worker",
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
        silence.silence(True)
        visibility, witness["hidden_by"] = hide_page(page)
        if spec.canary:
            canary = lifecycle_fault_pages()
            open_empty_conversation(canary, server)
            session_c = current_session_id(canary)
            canary_peer = peer_id(canary)
            witness.update(session_c=session_c, canary_peer=canary_peer)
        witness["victim"] = {k: victim.get(k) for k in ("index", "pid", "incarnation")}
        kill_offset = log.stat().st_size
        killed_at_ms = time.time() * 1000
        _kill(cast(int, victim["pid"]))
        if spec.kill_the_job:
            job_held = wait_for_held(
                log,
                kill_offset,
                spec.seam,
                within_s=_JOB_HELD_WITHIN_S,
                turn_id=first,
                session_id=session_a,
            )
            # With no job at all, there is nothing to kill: that is this case's red.
            started = _jobs(records(log, kill_offset), session_a)
            if started and (
                job_held is None
                or not str(job_held.get("pc_id", "")).startswith("recovery-")
                or job_held.get("pid") == victim.get("pid")
            ):
                void_carrier(
                    f"{case}: the recovery job never reached U1's boundary",
                    {"job_held": job_held, "jobs": started} | witness,
                    pending={},
                    explains={},
                )
            if job_held is not None:
                job_victim = _warm_record(log, job_held["service.instance.id"])
                witness["job_victim"] = {
                    k: job_victim.get(k) for k in ("index", "pid", "incarnation")
                }
                _kill(cast(int, job_victim["pid"]))
        drive_seam(server, spec.seam, "release", session_id=session_a)
        released = True
        answer_window_started = time.monotonic()
        delivery = observe_stored_answers(
            server, session_a, 2, deadline=answer_window_started + _ANSWERED_WITHIN_S,
        )
        answer_window_ended = time.monotonic()
        answered = delivery.answered_at is not None
        canary_after = (
            None
            if canary is None
            else {
                "peer": peer_id(canary),
                "status": canary.locator("#status").text_content(),
            }
        )
    finally:
        if not released:
            cleanup.release(spec.seam, session_id=session_a)
        if visibility is not None:
            show_page(page, visibility)
    end_offset = log.stat().st_size
    liveness = r2_findings(records(log, start_offset, end_offset), evidence=[])
    responsive = delivery.timeouts == 0 and liveness.clear
    print_gate_assertion(
        _AC, _CLAIM, {"session_reads_responsive": responsive, "two_answers_observed": answered},
        start="after release of U1's boundary",
        end=f"delivery or {_ANSWERED_WITHIN_S:g} s after release",
        measured={"start_monotonic": answer_window_started, "end_monotonic": answer_window_ended,
                  "read_timeouts": delivery.timeouts, "unresponsive": liveness.misses,
                  "answered_monotonic": delivery.answered_at},
        witness=witness,
    )

    window = records(log, start_offset, end_offset)
    after_the_kill = records(log, kill_offset, end_offset)
    if responsive and _named(window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}):
        void_carrier(
            f"{case}: a seam let go at its deadline",
            {"window": window[-40:]},
            pending={},
            explains={},
        )
    if responsive and let_go_before_its_death(window, held):
        void_carrier(
            "the barrier let go before the kill, so the kill was past its boundary",
            {"let_go": let_go_before_its_death(window, held)},
            pending={},
            explains={},
        )
    jobs = _jobs(after_the_kill, session_a)
    first_job_after_ms = None if not jobs else _wall_ms(jobs[0]) - killed_at_ms
    commits = [
        record.get("turn_id")
        for record in _named(after_the_kill, **{"event.name": "voice.reply_committed"})
        if record.get("session_id") == session_a
    ]
    committers = [
        record.get("pc_id")
        for record in _named(after_the_kill, **{"event.name": "voice.reply_committed"})
        if record.get("session_id") == session_a
    ]
    committed_in = {
        record.get("service.instance.id")
        for record in _named(after_the_kill, **{"event.name": "voice.reply_committed"})
        if record.get("session_id") == session_a
    }
    u1_decodes = _named(
        after_the_kill, **{"event.name": "voice.decode_started", "turn_id": first}
    )
    u2_decodes = _named(
        after_the_kill, **{"event.name": "voice.decode_started", "turn_id": second}
    )
    stored_a = _session(server, session_a)
    stored_c = None if session_c is None else _session(server, session_c)
    retired_canary = [
        record
        for record in after_the_kill
        if record.get("event.name") == "voice.retirement"
        and record.get("pc_id") == canary_peer
    ]
    measured: dict[str, object] = {
        "answered": answered,
        "jobs": [
            {k: job.get(k) for k in ("pc_id", "service.instance.id", "timestamp")}
            for job in jobs
        ],
        "first_job_after_kill_ms": first_job_after_ms,
        "commits": commits,
        "committers": committers,
        "committed_in": sorted(str(instance) for instance in committed_in),
        "user_turns_a": [
            _user_turns_of(stored_a, first),
            _user_turns_of(stored_a, second),
        ],
        "answers_a": _answers(stored_a),
        "c": None
        if stored_c is None
        else {
            "user_turns": _user_turns_of(stored_c, first)
            + _user_turns_of(stored_c, second),
            "answers": _answers(stored_c),
        },
        "u1_decodes_after_kill": len(u1_decodes),
        "u2_decodes_after_kill": len(u2_decodes),
        "canary_after": canary_after,
        "canary_retired": len(retired_canary),
        "job_held": None
        if job_held is None
        else {k: job_held.get(k) for k in ("pc_id", "pid", "incarnation")},
    }
    print(f"[c3-part5:{case}] " + json.dumps(measured | witness, default=str))
    window_gate = partial(
        gate,
        start="release of the seam after the SIGKILL",
        end="A's second stored answer (<= 240 s)",
        measured=measured,
        witness=witness,
    )

    promptly = first_job_after_ms is not None and first_job_after_ms <= (
        _STARTS_WITHIN_S * 1000
    )
    window_gate({"recovery_started_promptly": promptly})
    assert promptly, f"no recovery job started within 30 s of the kill: {measured!r}"
    once_in_order = (
        answered
        and measured["user_turns_a"] == [1, 1]
        and measured["answers_a"] == 2
        and commits == [first, second]
        and all(str(pc).startswith("recovery-") for pc in committers)
    )
    window_gate({"each_answered_once_in_order": once_in_order})
    assert once_in_order, (
        f"U1 and U2 were not each answered once, in order: {measured!r}"
    )
    elsewhere = stored_c is None or (
        cast("Mapping[str, int]", measured["c"]) == {"user_turns": 0, "answers": 0}
    )
    window_gate({"nothing_elsewhere": elsewhere})
    assert elsewhere, f"another conversation took my messages: {measured!r}"
    if case == "after_recognition":
        not_again = not u1_decodes and len(u2_decodes) >= 1
        window_gate({"recognition_not_decoded_again": not_again})
        assert not_again, f"U1's stored recognition was decoded again: {measured!r}"
    if spec.canary:
        still_live = (
            canary_after is not None
            and canary_after["peer"] == canary_peer
            and canary_after["status"] == "listening"
            and not retired_canary
        )
        window_gate({"canary_still_live": still_live})
        assert still_live, f"recovery took the canary's conversation: {measured!r}"
    if spec.kill_the_job:
        held_by = None if job_held is None else job_held.get("pc_id")
        finished_by = {str(pc) for pc in committers if pc != held_by and pc is not None}
        dead: set[object] = {held.get("service.instance.id")}
        if job_held is not None:
            dead.add(job_held.get("service.instance.id"))
        another = (
            answered
            and job_held is not None
            and bool(finished_by)
            and bool(committed_in)
            and not committed_in & dead
        )
        window_gate({"another_incarnation_finished": another})
        assert another, f"no other incarnation finished the work: {measured!r}"
    assert responsive, f"R2 liveness or status reads failed: {delivery}, {liveness.misses}"
    cleanup.judge()
