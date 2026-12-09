"""No conversation's closing runs while I wait for an answer, in whichever worker (LD22).

A conversation that ends is written up in the worker that held it: a summary, a
distillation, a recap, a title, each the one local model under another name. The
next conversation is hosted in another worker, and its owner's reply queues behind
that write-up on the same model. Measured: a 77 s reply against 21-30 s alone,
because each worker saw only its own owner (S7g's RCA, C2 S7h).

Conversation 1 is held in one worker and ends; conversation 2 is live in the other.
Once conversation 1's distill request reaches Ollama, the owner speaks into
conversation 2. The test holds the provider completion open while the owner
records and the reply starts. The finalizer can cancel the call at any point.

**Observation windows (G-17).** The cursor opens before conversation 1's first turn.
Identity: from there to the turn's admission, which names the worker that admitted
it. Yield: the write-up's attempts started and not ended at the admission (witness:
at least the distillation awaited before speaking) must end, given up, by the
answer's landing. Zero starts: from the admission to the answer's landing
(`llm.attempt operation=reply outcome=success` for the turn), no housekeeping
`llm.attempt_started` in any process; its witness is that window's own reply
`llm.attempt_started`, read from the same log.

RED before S7h: the closing worker sees only its own floor, so the distillation runs
on through the owner's wait.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.browser_fixtures import production_env, track_push_server
from tests.suites.e2e.carrier_guards import reply_observation_s
from tests.suites.e2e.test_voice_real_pipeline import (
    CONNECT_BUDGET_MS,
    TURN_SETTLE_TIMEOUT_MS,
    _say_the_sentence,  # pyright: ignore[reportPrivateUsage]
    _watch_the_wire,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import process_identities
from tests.utils import ac12_distill_gate
from tests.utils.ac12_distill_gate import GATE_DIRECTORY, DistillGate
from tests.utils.gate_marker import GateMarker
from tests.utils.isolated_server import _SCRATCH_ROOT, _serve_isolated
from tests.utils.server_events import JsonRecord, ServerEventCursor

pytestmark = [pytest.mark.e2e, pytest.mark.browser_process_isolated]

#: Every model call a process makes for itself rather than for a turn.
_HOUSEKEEPING: Final = frozenset({"summary", "distill", "judge", "recap", "title"})
_CLOSING_EVENT: Final = "voice.session_closing"
#: A real model's first answer, on a lane that shares one model server.
_ANSWERED_WITHIN_S: Final = reply_observation_s()
#: Grace, the settle after an ending, a connect's own hold, then a summary.
_WRITE_UP_UNDER_WAY_WITHIN_S: Final = 300.0


@pytest.fixture
def distill_gate() -> DistillGate:
    _SCRATCH_ROOT.mkdir(exist_ok=True)
    data_dir = Path(tempfile.mkdtemp(prefix="real-voice-", dir=_SCRATCH_ROOT))
    return DistillGate(data_dir / GATE_DIRECTORY)


@pytest.fixture(name="real_voice_server")
def ac12_real_voice_server(distill_gate: DistillGate) -> Iterator[str]:
    yield from track_push_server(
        "real_voice_server",
        _serve_isolated(
            distill_gate.directory.parent,
            test_mode=False,
            wait_for_warm_models=True,
            extra_env=production_env("real_voice_server"),
            worker_startup_hook=Path(ac12_distill_gate.__file__),
        ),
    )


def _named(record: JsonRecord, event: str, **fields: object) -> bool:
    return record.get("event.name") == event and all(
        record.get(key) == value for key, value in fields.items()
    )


def _at(record: JsonRecord) -> str:
    """ISO-8601 with a fixed width and zone, so it orders as a string."""
    return cast(str, record["timestamp"])


def _attempts(
    records: Sequence[JsonRecord],
) -> list[tuple[JsonRecord, JsonRecord | None]]:
    """Each housekeeping start with its end, if one came.

    A closing's calls share one span, so they pair in order within it.
    """
    open_by: dict[tuple[object, object, object], list[JsonRecord]] = {}
    paired: list[tuple[JsonRecord, JsonRecord | None]] = []
    ends: dict[int, JsonRecord] = {}
    for record in records:
        if record.get("operation") not in _HOUSEKEEPING:
            continue
        key = (
            record.get("service.instance.id"),
            record.get("span_id"),
            record.get("operation"),
        )
        if _named(record, "llm.attempt_started"):
            open_by.setdefault(key, []).append(record)
            paired.append((record, None))
        elif _named(record, "llm.attempt") and open_by.get(key):
            ends[id(open_by[key].pop(0))] = record
    return [(started, ends.get(id(started))) for started, _ in paired]


def _brief(record: JsonRecord | None) -> Mapping[str, object] | None:
    if record is None:
        return None
    return {
        key: record.get(key)
        for key in ("timestamp", "service.instance.id", "operation", "outcome")
    }


def test_no_housekeeping_runs_while_i_wait_for_an_answer_in_another_worker(
    webrtc_page: Page,
    loop_aligned_speaking_page: Page,
    real_voice_server: str,
    distill_gate: DistillGate,
) -> None:
    first, second, server = webrtc_page, loop_aligned_speaking_page, real_voice_server
    real_voice_server_log_path = distill_gate.directory.parent / "server.log"
    with ServerEventCursor(real_voice_server_log_path) as cursor:
        first.goto(f"{server}/")
        history = first.locator("#history")
        if history.is_visible():
            history.click()
        first.locator("#session-new").click()
        expect(first.locator("#status")).to_have_text(
            "listening", timeout=CONNECT_BUDGET_MS
        )
        first.locator("#text-toggle").click()
        first_turn = "I want to think about a demanding day at work."
        first.locator("#text").fill(first_turn)
        first.locator("#text").press("Enter")
        held = cursor.wait_for(
            lambda record: _named(record, "llm.attempt_started", operation="reply"),
            timeout=_ANSWERED_WITHIN_S,
        ).record
        cursor.wait_for(
            lambda record: (
                _named(record, "voice.reply_archived")
                and record.get("service.instance.id") == held.get("service.instance.id")
            ),
            timeout=_ANSWERED_WITHIN_S,
        )
        x = held.get("service.instance.id")
        assert isinstance(x, str)
        distill_gate.arm(x, first_turn)

        # Conversation 1 still holds its worker when 2 is placed, so 2 goes to the
        # other one, and 2's commit ends 1. The first page's owner-left names that
        # page (C2 S9), so it ends 1 and never 2.
        _watch_the_wire(second)
        second.goto(f"{server}/")
        history = second.locator("#history")
        if history.is_visible():
            history.click()
        with second.expect_response(
            lambda response: (
                "/api/offer" in response.url and response.request.method == "POST"
            )
        ):
            second.locator("#session-new").click()
        first.goto("about:blank")
        expect(second.locator("#status")).to_have_text(
            "listening", timeout=CONNECT_BUDGET_MS
        )

        started = cursor.wait_for(
            lambda record: _named(record, _CLOSING_EVENT, outcome="started"),
            timeout=_WRITE_UP_UNDER_WAY_WITHIN_S,
        ).record
        distill_deadline = time.monotonic() + _WRITE_UP_UNDER_WAY_WITHIN_S
        distilling = cursor.wait_for(
            lambda record: (
                _named(record, "llm.attempt_started", operation="distill")
                and record.get("service.instance.id") == x
            ),
            timeout=_WRITE_UP_UNDER_WAY_WITHIN_S,
        ).record
        trace_id, span_id = distilling.get("trace_id"), distilling.get("span_id")
        assert isinstance(trace_id, str)
        assert isinstance(span_id, str)
        while not distill_gate.engaged(x, trace_id, span_id):
            assert time.monotonic() < distill_deadline, (
                f"AC-12 distill provider request did not enter its gate: {distilling!r}"
            )
            time.sleep(0.025)

        _say_the_sentence(second)
        admitted = cursor.wait_for(
            lambda record: (
                _named(record, "voice.turn_admission_sent", outcome="accepted")
                and record.get("service.instance.id") != x
                and isinstance(record.get("turn_id"), str)
                and _at(record) > _at(distilling)
            ),
            timeout=_ANSWERED_WITHIN_S,
        ).record
        turn = admitted.get("turn_id")
        y = admitted.get("service.instance.id")
        reply_deadline = time.monotonic() + TURN_SETTLE_TIMEOUT_MS / 1000
        cursor.wait_for(
            lambda record: (
                _named(record, "llm.attempt_started", operation="reply", turn_id=turn)
                and record.get("service.instance.id") == y
                and _at(record) >= _at(admitted)
            ),
            timeout=TURN_SETTLE_TIMEOUT_MS / 1000,
        )
        remaining = reply_deadline - time.monotonic()
        assert remaining > 0, "the reply start exhausted the turn settlement budget"
        landed = cursor.wait_for(
            lambda record: (
                _named(
                    record,
                    "llm.attempt",
                    operation="reply",
                    outcome="success",
                    turn_id=turn,
                )
                and record.get("service.instance.id") == y
                and _at(record) >= _at(admitted)
            ),
            timeout=remaining,
        ).record
        records = [event.record for event in cursor.snapshot()]
        assert not (distill_gate.directory / "expired").exists(), (
            "AC-12 distill gate expired"
        )
        # Let the finalizer decide whether to yield for the full observation.
        distill_gate.release()

    processes = process_identities(real_voice_server_log_path)
    attempts = _attempts(records)
    in_flight = [
        (start, end)
        for start, end in attempts
        if _at(start) <= _at(admitted) and (end is None or _at(end) > _at(admitted))
    ]
    not_given_up = [
        (start, end)
        for start, end in in_flight
        if end is None or _at(end) > _at(landed) or end.get("outcome") == "success"
    ]
    started_while_waiting = [
        start for start, _ in attempts if _at(admitted) <= _at(start) <= _at(landed)
    ]
    reply_started = [
        record
        for record in records
        if _named(record, "llm.attempt_started", operation="reply", turn_id=turn)
        and record.get("service.instance.id") == y
        and _at(admitted) <= _at(record) <= _at(landed)
    ]
    deciding: dict[str, object] = {
        "main": processes.main,
        "workers": sorted(processes.workers),
        "conversation_1_worker": x,
        "conversation_2_worker": y,
        "closing_started": _at(started),
        "admitted": _at(admitted),
        "landed": _at(landed),
        "in_flight": [[_brief(start), _brief(end)] for start, end in in_flight],
        "started_while_waiting": [_brief(start) for start in started_while_waiting],
        "reply_started_in_window": len(reply_started),
    }
    print("[arbitration] " + json.dumps(deciding, sort_keys=True), flush=True)
    gate = GateMarker(
        "AC-12",
        "no-housekeeping-runs-while-waiting-in-another-worker",
        start="turn admission in conversation 2",
        end="reply llm.attempt success for that turn",
        conversation_1_worker=x,
        conversation_2_worker=y,
    )
    gate.measured.update(
        in_flight_count=len(in_flight),
        not_given_up_count=len(not_given_up),
        started_while_waiting_count=len(started_while_waiting),
        reply_started_in_window=len(reply_started),
    )
    in_two_workers = x in processes.workers and y in processes.workers and x != y
    gate.record({"conversations_in_two_workers": in_two_workers})
    assert in_two_workers, (
        f"the two conversations were not in two workers: {deciding!r}"
    )
    gate.record({"reply_started_in_window": bool(reply_started)})
    assert reply_started, f"the window holds no reply attempt of its own: {deciding!r}"
    distill_in_flight = any(start is distilling for start, _ in in_flight)
    gate.record({"housekeeping_in_flight_witnessed": distill_in_flight})
    assert distill_in_flight, (
        f"no write-up was on the model when the owner started waiting: {deciding!r}"
    )
    gate.record({"in_flight_housekeeping_yielded": not not_given_up})
    assert not not_given_up, (
        f"a write-up on the model kept it while the owner waited: {deciding!r}"
    )
    gate.record({"no_housekeeping_started_while_waiting": not started_while_waiting})
    assert not started_while_waiting, (
        f"a write-up took the model while the owner waited: {deciding!r}"
    )
    gate.emit()
