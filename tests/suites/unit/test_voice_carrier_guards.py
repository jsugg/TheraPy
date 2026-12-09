"""Causal carrier and clock contracts; no browser or real waiting."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from therapy.inference.client import configured_deadline_s, warm_timeout_s
from therapy.inference.decode_progress import WEDGED_NOTICE_S
from therapy.memory.store import CONNECT_TIMEOUT_S, VOICE_INTAKE_CLAIM_LEASE_S
from therapy.voice.recovery_policy import (
    DECODE_PASSES_PER_RECORDING,
    FOREGROUND_REPLY_DEADLINE_S,
    VOICE_RECOVERY_ATTEMPTS,
    VOICE_REPLY_OUTER_BOUND_S,
    VOICE_SYNTHESIS_ATTEMPTS,
    recognized_reply_observation_s,
)


def _commit_allowance_s() -> float:
    # One SQLite lock limit and the existing five-second write-outcome margin.
    return CONNECT_TIMEOUT_S + 5.0


def _expected_reply_stages(*, recover: bool) -> tuple[float, float]:
    write = _commit_allowance_s()
    claims = VOICE_RECOVERY_ATTEMPTS if recover else 1
    model_and_commit = claims * FOREGROUND_REPLY_DEADLINE_S + claims * write
    # Synthesis retries have their own cap, writes and single inference warm window.
    archive_extra = VOICE_SYNTHESIS_ATTEMPTS * VOICE_REPLY_OUTER_BOUND_S
    archive_extra += VOICE_SYNTHESIS_ATTEMPTS * write + warm_timeout_s()
    return model_and_commit, archive_extra


def _expected_process_placement_guards() -> tuple[float, float]:
    write, warm = _commit_allowance_s(), warm_timeout_s()
    placements = VOICE_RECOVERY_ATTEMPTS * (warm + VOICE_INTAKE_CLAIM_LEASE_S)
    handoff_writes = (VOICE_RECOVERY_ATTEMPTS - 1) * write
    # Each decode pass spans admission, execution and verdict transport.
    passes = VOICE_RECOVERY_ATTEMPTS * DECODE_PASSES_PER_RECORDING
    decode = passes * (2 * configured_deadline_s() + WEDGED_NOTICE_S)
    model, synthesis = _expected_reply_stages(recover=True)
    words = placements + warm + handoff_writes + decode + write + model
    return words, words + synthesis


@pytest.mark.parametrize("recover", [False, True], ids=["one-claim", "with-recovery"])
def test_archive_observation_has_an_independent_synthesis_allowance(recover: bool) -> None:
    model, synthesis = _expected_reply_stages(recover=recover)
    assert recognized_reply_observation_s(recover=recover) == model
    assert recognized_reply_observation_s(recover=recover, voice=True) == model + synthesis, (
        "archive observation lost a synthesis attempt, write, or the single warm allowance"
    )


def test_process_placement_has_one_window_for_words_and_archived_voice() -> None:
    from tests.suites.e2e import (
        test_speech_is_recognised_and_spoken_outside_the_voice_process as carrier,
    )

    words, archive = _expected_process_placement_guards()
    assert carrier.ANSWER_BUDGET_MS == math.ceil(words * 1000)
    assert math.isclose(carrier.ARCHIVE_BUDGET_S, archive)


def test_a_healthy_archive_past_the_old_guard_can_still_be_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.suites.e2e import (
        test_speech_is_recognised_and_spoken_outside_the_voice_process as carrier,
    )

    old_guard = 120.0
    pair_budget = FOREGROUND_REPLY_DEADLINE_S + VOICE_REPLY_OUTER_BOUND_S
    # Put the archive between the old wait and the sum of two healthy phases.
    archive_at = (old_guard + pair_budget) / 2
    reply_at = archive_at * FOREGROUND_REPLY_DEADLINE_S / pair_budget
    assert reply_at < FOREGROUND_REPLY_DEADLINE_S
    assert archive_at - reply_at < VOICE_REPLY_OUTER_BOUND_S
    assert old_guard < archive_at
    log = tmp_path / "server.log"
    log.touch()
    phases = iter((
        (reply_at, '{"event.name":"voice.reply_committed","outcome":"inserted"}\n'),
        (archive_at, '{"event.name":"voice.reply_archived"}\n'),
    ))
    next_event = next(phases, None)
    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now, next_event
        now += seconds
        while next_event is not None and next_event[0] <= now:
            with log.open("a", encoding="utf-8") as handle:
                handle.write(next_event[1])
            next_event = next(phases, None)

    monkeypatch.setattr(carrier, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    # The negative uses the same reporter/timeline and the prior 120-second ceiling.
    observe = carrier._await_archived_reply  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(AssertionError, match="reply was never archived"):
        observe(log, 0, deadline=old_guard)
    assert "voice.reply_committed" in log.read_text(encoding="utf-8")
    observe(log, 0, deadline=carrier.ARCHIVE_BUDGET_S)
    assert next_event is None


def test_third_device_seam_spans_voiced_departure_and_later_control() -> None:
    from tests.suites.e2e import (
        test_a_third_device_takes_over_while_two_answers_finish as carrier,
    )
    from tests.suites.e2e.test_my_reconnection_stalls_while_my_message_is_being_understood import (
        INFERENCE_CEILING_MS,
    )
    from tests.suites.e2e.voice_helpers import CONNECT_CEILING_MS
    from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
    from therapy.voice.lifecycle_seams import SEAM_DEADLINES_S

    _, archive = _expected_process_placement_guards()
    assert math.isclose(carrier._ANSWERED_WITHIN_S, archive)  # pyright: ignore[reportPrivateUsage]
    deadline = carrier._HOLD_DEADLINE_S  # pyright: ignore[reportPrivateUsage]
    assert deadline == SEAM_DEADLINES_S["hold_departure_completion"]
    # Browser commands for hide, B setup/capture/control, and C setup.
    browser = (6 + 10 + 7 + 2 + 8) * BROWSER_COMMAND_TIMEOUT_S
    # Capture playback and the pre-capture heartbeat observation.
    fixture = 5.0 + 5.0
    # Four connection waits, B/C promotions, B acceptance and B retirement.
    connections = 4 * CONNECT_CEILING_MS / 1000
    transitions = 4 * carrier._EVENT_WITHIN_S  # pyright: ignore[reportPrivateUsage]
    # C's first-send witness plus arm/release/status/profile HTTP and memory sampling.
    witnesses = INFERENCE_CEILING_MS / 1000 + 4 * 10.0 + 15.0
    assert math.isclose(deadline, archive + browser + fixture + connections + transitions + witnesses), (
        "the armed interval no longer covers the voiced departure and the complete B/C control trace"
    )


@pytest.mark.parametrize(("attempts", "passes", "outage", "expected"), [
    (2, 1, True, 34 + 29 + 31 + 7),
    (3, 3, True, 153 + 29 + 62 + 7),
    (1, 1, False, 17 + 7),
])
def test_words_wait_covers_every_entered_decode(
    attempts: int, passes: int, outage: bool, expected: int,
) -> None:
    from therapy.voice.recovery_policy import recording_observation_s

    assert recording_observation_s(
        decode_s=17, passes=passes, attempts=attempts, outage_s=29 if outage else 0,
        handoff_s=31, words_write_s=7,
    ) == expected


def test_return_window_reports_the_causal_drop_before_cleanup() -> None:
    from tests.suites.e2e.carrier_guards import (
        FailedReturnEvidence,
        failed_return_evidence,
    )

    start = {"event.name": "voice.answer_detached", "outcome": "started", "pc_id": "a", "session_id": "s"}
    cancel = {**start, "outcome": "cancelled"}
    sibling = {**cancel, "pc_id": "b"}
    drop = {"event.name": "voice.claim_ended", "outcome": "let_go",
            "turn_ids": "u,v", "pc_id": "a", "session_id": "s"}
    wedge = {"event.name": "inference.wedged"}
    records = [start, sibling, drop, cancel, wedge]

    def observe(cutoff: int) -> FailedReturnEvidence:
        return failed_return_evidence(records[:cutoff], peer="a", session="s", turn="u")

    before_cleanup = observe(2)
    assert before_cleanup.started == [start]
    assert before_cleanup.cancelled == []
    assert before_cleanup.claim_drops == []
    assert before_cleanup.wedges == []
    assert observe(3).claim_drops == [drop]
    assert observe(4).cancelled == [cancel]
    assert observe(5).wedges == [wedge]


def test_status_line_timeout_is_red_even_when_both_answers_arrive_within_the_window() -> None:
    from tests.suites.e2e.carrier_guards import observe_answer_count

    now = 0.0
    allowances: list[float] = []
    seen = iter([0, TimeoutError(), 2])

    def request(timeout_s: float) -> int:
        allowances.append(timeout_s)
        response = next(seen)
        if isinstance(response, TimeoutError):
            advance(timeout_s)
            raise response
        return response

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    verdict = observe_answer_count(
        request, 2, deadline=10, request_s=7, poll_s=1, clock=lambda: now, wait=advance
    )
    assert verdict.answered_at == 9
    assert verdict.timeouts == 1
    assert allowances == [7, 7, 1]


def test_decode_expiry_is_reported_separately_from_the_armed_synthesis() -> None:
    from tests.suites.e2e.carrier_guards import armed_batch_boundary

    assert armed_batch_boundary(
        {"event.name": "inference.wedged", "operation": "transcribe"}, "session"
    ) == "decode_exhausted_before_synthesis"
    assert armed_batch_boundary(
        {"event.name": "inference.wedged", "operation": "synthesize"}, "session"
    ) is None
    assert armed_batch_boundary(
        {"event.name": "inference.synthesis_stall", "session_id": "session", "outcome": "started"},
        "session",
    ) == "synthesis_hold_started"
    assert armed_batch_boundary(
        {"event.name": "inference.synthesis_stall", "session_id": "foreign", "outcome": "started"},
        "session",
    ) is None
