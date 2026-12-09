"""The worker hosting my conversation dies mid-answer: my page recovers, and I am answered.

C2 T14 and step S7f: only a process's exit makes a worker dead (LD10), and then main
frees its slots, routes and lanes and releases its intake claims by `pc_id:` prefix,
and the pool replaces it. Real Chrome and real models on `lifecycle_fault_server`,
two workers, with a real SIGKILL through the container the server runs in. The worker
dies at U's pre-commit barrier, holding U's claim with no stored answer. Main
must observe the exact child's exit and receipt before a successor claims U;
ordinary expiry cannot pass this causal assertion.

**Observation window (G-17).** From the cursor opening before the press to `/ready`
reading `workers: ready` after the third connection is promoted. The deciding values
are printed from a `finally`, so a red run still shows them.

**RED if T14 is missing.** No receipt for U even if ordinary recovery answers it.
No `worker_gone`: main keeps a dead route, the page's
recovery is refused or lands on the dead incarnation.

**Mutation (G-14).** In `dispatcher.worker_gone`, omit the dead peer's claim release.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Final, cast

import pytest
from playwright.sync_api import ConsoleMessage, Page, expect

from tests.suites.e2e.carrier_guards import (
    check_worker_death_order,
    death_released_turn,
    model_start_observation_s,
    recognized_reply_observation_s,
    successor_claimed_turn,
    worker_kill_observed,
)
from tests.suites.e2e.inference_fault import readiness, records
from tests.suites.e2e.lifecycle_carriers import CleanupReleases, drive_seam
from tests.suites.e2e.voice_helpers import (
    SPOKEN_PHRASES,
    capture_turn_ids,
    current_session_id,
    open_empty_conversation,
    play_spoken_fixture,
    press_held_utterance,
    process_identities,
    release_held_utterance,
    session_turns_or_unmaterialized,
)
from tests.utils.deadline import declared_wait
from tests.utils.gate_marker import GateMarker
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S, wait_for_async_predicate
from tests.utils.server_events import JsonRecord, ServerEventCursor
from therapy.voice.lifecycle_seams import SEAM_DEADLINES_S

pytestmark = pytest.mark.e2e

#: A real decode and the first of a real reply model's turn on a shared box.
_REPLY_STARTS_WITHIN_S: Final = model_start_observation_s()
_PRE_COMMIT: Final = "hold_before_canonical_commit"
# From model start through the foreground reply and its write handoff.
_PRE_COMMIT_WITHIN_S: Final = recognized_reply_observation_s(recover=False)
#: An exec into the container; the kill itself takes no time.
_KILL_WITHIN_S: Final = 30.0
#: Chrome's consent failure, the client's quiet grace and its reconnect budget, and
#: a real build, on a shared box.
_RECOVERS_WITHIN_S: Final = 90.0
#: Allow bounded post-recognition recovery attempts; the receipt proves causality.
_ANSWERED_WITHIN_MS: Final = round(recognized_reply_observation_s() * 1000)
#: One real worker warm-up beside a conversation (harness-impact: ≈ 18 s quiet).
_REPLACED_WITHIN_S: Final = 120.0
_READY_WITHIN_MS: Final = 30_000


def _kill(pid: int) -> None:
    """SIGKILL, by the shell's builtin: the image has no `ps` and may have no `kill`."""
    killed = subprocess.run(
        ["docker", "compose", "exec", "-T", "therapy", "sh", "-c", f"kill -KILL {pid}"],
        capture_output=True,
        text=True,
        timeout=_KILL_WITHIN_S,
        check=False,
    )
    assert killed.returncode == 0, f"the worker was not killed: {killed.stderr!r}"


def _warm_record(log: Path, instance: object) -> Mapping[str, object]:
    """This process's own `worker.warm`: its pid, index and incarnation."""
    (record,) = [
        record
        for record in records(log)
        if record.get("event.name") == "worker.warm"
        and record.get("service.instance.id") == instance
    ]
    return record


def _a_peer_promoted_outside(
    dead: object, *known: object
) -> Callable[[JsonRecord], bool]:
    def promoted(record: JsonRecord) -> bool:
        return (
            record.get("event.name") == "voice.peer_promotion"
            and record.get("operation") == "promoted"
            and record.get("service.instance.id") != dead
            and record.get("pc_id") not in known
        )

    return promoted


def _reply_attempts(cursor: ServerEventCursor, turn_id: str) -> list[JsonRecord]:
    return [
        event.record
        for event in cursor.snapshot()
        if event.record.get("event.name") == "llm.attempt_started"
        and event.record.get("operation") == "reply"
        and event.record.get("turn_id") == turn_id
    ]


def _answers(payload: Mapping[str, object]) -> int:
    turns = cast("list[Mapping[str, object]]", payload.get("turns", []))
    return sum(turn.get("role") == "assistant" for turn in turns)


def _workers_ready(server: str) -> bool:
    return readiness(server).get("workers") == "ready"


def test_the_worker_under_my_conversation_dies_and_i_am_still_answered(
    lifecycle_fault_page: Page,
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    page, server = lifecycle_fault_page, lifecycle_fault_server
    log = lifecycle_fault_server_log_path
    peer_states: list[str] = []

    def note_peer_state(message: ConsoleMessage) -> None:
        if message.text.startswith("[peer] state="):
            peer_states.append(message.text.removeprefix("[peer] state="))

    page.on("console", note_peer_state)
    open_empty_conversation(page, server)
    session = current_session_id(page)
    before = capture_turn_ids(page)
    press_held_utterance(page)
    opened = capture_turn_ids(page) - before
    assert len(opened) == 1, f"one press opened {len(opened)} turns: {opened!r}"
    turn_id = opened.pop()

    deciding: dict[str, object] = {"session": session, "turn_id": turn_id}
    cleanup = CleanupReleases(server)
    released_seam = False
    with ServerEventCursor(log) as cursor, ExitStack() as observations:
        try:
            drive_seam(
                server, _PRE_COMMIT, "arm", session_id=session,
                deadline_s=SEAM_DEADLINES_S[_PRE_COMMIT],
            )
            try:
                play_spoken_fixture(page)
            finally:
                release_held_utterance(page)
            with declared_wait(_REPLY_STARTS_WITHIN_S + BROWSER_COMMAND_TIMEOUT_S, "U's reply started"):
                started = cursor.wait_for_fields(
                    {
                        "event.name": "llm.attempt_started",
                        "operation": "reply",
                        "turn_id": turn_id,
                    },
                    timeout=_REPLY_STARTS_WITHIN_S,
                ).record
            dead = started.get("service.instance.id")
            peer_a = started.get("pc_id")
            assert isinstance(peer_a, str), "U's reply attempt has no claimant"
            assert dead in process_identities(log).workers, "U is not in a worker"
            victim = _warm_record(log, dead)
            with declared_wait(_PRE_COMMIT_WITHIN_S + BROWSER_COMMAND_TIMEOUT_S, "U held before its first answer"):
                held = cursor.wait_for_fields(
                    {
                        "event.name": "test_seam", "operation": _PRE_COMMIT, "outcome": "held",
                        "session_id": session, "turn_id": turn_id, "pc_id": peer_a,
                        "pid": victim["pid"], "incarnation": victim["incarnation"],
                    },
                    timeout=_PRE_COMMIT_WITHIN_S,
                )
            deciding.update(dead=dead, peer_a=peer_a, victim=dict(victim), held=held.record)
            assert _answers(session_turns_or_unmaterialized(page, server, session)) == 0, (
                "the pre-commit barrier did not hold U's first answer"
            )
            states_at_the_kill = len(peer_states)
            # Capture a new file cursor, not the old watcher's possibly stale in-memory offset.
            after_kill_cut = observations.enter_context(ServerEventCursor(log))
            _kill(cast(int, victim["pid"]))
            exited = after_kill_cut.wait_for(
                lambda row: worker_kill_observed(row, victim=victim), timeout=_RECOVERS_WITHIN_S,
            )
            receipt = after_kill_cut.wait_for(
                lambda row: death_released_turn(row, peer=peer_a, turn=turn_id),
                timeout=_RECOVERS_WITHIN_S,
            )
            assert not any(
                row.get("event.name") == "test_seam" and row.get("operation") == _PRE_COMMIT
                and row.get("outcome") == "released_by_timeout" and row.get("pc_id") == peer_a
                for row in (event.record for event in cursor.snapshot() if event.ordinal > held.ordinal)
            ), "the original worker's barrier expired before the kill observation"
            deciding.update(exit=dict(exited.record), death_release=dict(receipt.record))
            cleanup.release(_PRE_COMMIT, session_id=session)
            released_seam = True
            next_claim = after_kill_cut.wait_for(
                lambda row: successor_claimed_turn(
                    row, session=session, turn=turn_id, previous_peer=peer_a, victim=victim,
                ),
                timeout=_RECOVERS_WITHIN_S,
            )
            check_worker_death_order(
                exited=exited.ordinal, released=receipt.ordinal, claimed=next_claim.ordinal,
            )
            deciding["successor_claim"] = dict(next_claim.record)

            # What the page does about it: the peer goes, and it connects again.
            recovered = cursor.wait_for(
                _a_peer_promoted_outside(dead, peer_a), timeout=_RECOVERS_WITHIN_S
            ).record
            peer_b = recovered.get("pc_id")
            deciding["peer_b"] = peer_b
            expect(page.locator("#status")).to_have_text(
                "listening", timeout=_READY_WITHIN_MS
            )
            deciding["peer_states_after_the_kill"] = peer_states[states_at_the_kill:]
            assert set(peer_states[states_at_the_kill:]) & {
                "disconnected",
                "failed",
            }, "the page never saw its peer go, so this was not that peer dying"
            assert current_session_id(page) == session, "the page lost its conversation"

            # My answer: the recovered conversation or a recovery job took U.
            with declared_wait(_ANSWERED_WITHIN_MS / 1000 + BROWSER_COMMAND_TIMEOUT_S, "my answer stored"):
                wait_for_async_predicate(
                    page,
                    """async ([server, sessionId, phrases]) => {
                      const response = await fetch(`${server}/api/sessions/${sessionId}`);
                      if (!response.ok) return false;
                      const payload = await response.json();
                      const turns = Array.isArray(payload.turns) ? payload.turns : [];
                      const heard = turns.some((turn) => (
                        turn?.role === 'user' && phrases.some(
                          (phrase) => String(turn?.text || '').toLowerCase().includes(phrase)
                        )
                      ));
                      return heard && turns.some((turn) => turn?.role === 'assistant');
                    }""",
                    [server, session, list(SPOKEN_PHRASES)],
                    timeout=_ANSWERED_WITHIN_MS,
                )
            expect(page.locator(".msg.assistant")).to_have_count(
                1, timeout=_READY_WITHIN_MS
            )
            stored = session_turns_or_unmaterialized(page, server, session)
            attempts = _reply_attempts(cursor, turn_id)
            deciding.update(
                answers=_answers(stored),
                attempts=[
                    (attempt.get("pc_id"), attempt.get("service.instance.id"))
                    for attempt in attempts
                ],
            )
            gate = GateMarker(
                "AC-7",
                "worker-killed-mid-answer-still-answered-once",
                start="cursor opening before the press",
                end="/ready reading workers: ready after third connection promoted",
                session=session,
                turn_id=turn_id,
            )
            gate.measured.update(
                answers=deciding["answers"],
                attempts=deciding["attempts"],
                dead=dead,
                peer_a=peer_a,
                peer_b=peer_b,
            )
            one_answer = _answers(stored) == 1
            gate.record({"one_turn_one_answer": one_answer})
            assert one_answer, "one turn, one answer (AC-7)"
            claimants = [attempt.get("pc_id") for attempt in attempts]
            two_attempts = len(claimants) == 2
            gate.record({"two_reply_attempts": two_attempts})
            assert two_attempts, f"U's reply attempts: {claimants!r}"
            first_is_peer_a = claimants[0] == peer_a
            gate.record({"first_attempt_was_killed_peer": first_is_peer_a})
            assert first_is_peer_a, f"U's first attempt: {claimants!r}"
            second_matches_claim = claimants[1] == next_claim.record.get("pc_id")
            gate.record({"second_attempt_matches_successor_claim": second_matches_claim})
            assert second_matches_claim, (
                "the peer that answered U did not report the successor claim"
            )
            valid_successor = claimants[1] == peer_b or str(claimants[1]).startswith(
                "recovery-"
            )
            gate.record({"answered_by_recovered_peer_or_recovery": valid_successor})
            assert valid_successor, (
                "the answer came from neither the recovered conversation nor a "
                f"recovery job: {claimants!r}"
            )

            # The pool replaced it, and the next offer lands on its successor.
            fresh = cursor.wait_for(
                lambda record: (
                    record.get("event.name") == "worker.warm"
                    and record.get("index") == victim.get("index")
                    and record.get("incarnation") != victim.get("incarnation")
                    and record.get("outcome") == "success"
                ),
                timeout=_REPLACED_WITHIN_S,
            ).record
            successor = fresh.get("service.instance.id")
            deciding["successor"] = successor
            page.locator("#session-new").click()
            third = cursor.wait_for(
                _a_peer_promoted_outside(dead, peer_a, peer_b),
                timeout=_RECOVERS_WITHIN_S,
            ).record
            deciding["third"] = (third.get("pc_id"), third.get("service.instance.id"))
            gate.measured["successor"] = successor
            gate.measured["third"] = deciding["third"]
            landed_on_successor = third.get("service.instance.id") == successor
            gate.record({"next_offer_landed_on_successor": landed_on_successor})
            assert landed_on_successor, (
                "the free lane was the successor's, and the offer did not land there"
            )
            expect(page.locator("#status")).to_have_text(
                "listening", timeout=_READY_WITHIN_MS
            )
            pool_ready = _workers_ready(server)
            gate.record({"replaced_pool_ready": pool_ready})
            assert pool_ready, "the replaced pool does not read ready"
            gate.emit()
        finally:
            if not released_seam:
                cleanup.release(_PRE_COMMIT, session_id=session)
            deciding["unanswered_releases"] = cleanup.unanswered
            print("WORKER_KILLED " + json.dumps(deciding, default=str), flush=True)
    cleanup.judge()
