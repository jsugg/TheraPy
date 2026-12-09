"""The slow-voice carrier voids unmet stimuli and preserves earned REDs.

c3r4ft6c m2 slowvoice RUN 1 was RED on `A's reply queued 18901.129 ms, under
19000.0 ms: too short for HEAD's clock to have fired either`: a precondition,
raised as an `assert`, with every gated conjunct true and no product claim judged.

The carrier's own judgement (`_unmet_precondition`) and its own ending (`_void_on`)
are driven here over records shaped as the server writes them; nothing of the
carrier is replaced.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest

from tests.suites.e2e import (
    inference_fault,
)
from tests.suites.e2e import (
    test_my_answer_waiting_behind_another_conversations_slow_voice_keeps_its_voice as carrier,
)
from tests.suites.e2e.inference_fault import log_offset, records
from tests.utils import gate_void
from tests.utils.gate_void import declaration_of

_B: Final = "def9d1a09963420c91c0206b44521f35"
_A: Final = "431d3b5746364a238d9e8776a520f720"
_ALL_HELD: Final = {
    "no_deadline_for_my_answer": True,
    "reply_audio_archived": True,
    "no_request_cancelled": True,
}


@pytest.fixture(autouse=True)
def void_records_stay_out_of_the_lanes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A void declared here is this test's, not a lane's: its record goes nowhere read."""
    monkeypatch.setattr(gate_void, "VOID_RECORD_DIR", tmp_path / "gate-void")


def _stall(*, queued_behind_at_s: float | None = 39.4) -> list[dict[str, Any]]:
    """B's held batch as c3r4ft6c's run logged it, with the barrier's witness."""
    steps: list[tuple[str, float]] = [("started", 0.0), ("cancelled", 18.5)]
    if queued_behind_at_s is not None:
        steps.append(("queued_behind", queued_behind_at_s))
    steps.append(("ended", 61.5))
    return [
        {
            "event.name": "inference.synthesis_stall",
            "session_id": _B,
            "outcome": outcome,
            "monotonic_ns": int((1000.0 + at) * 1e9),
            "timestamp": f"2026-11-19T13:{27 + int((57.133 + at) // 60):02d}:"
            f"{(57.133 + at) % 60:06.3f}+00:00",
        }
        for outcome, at in steps
    ]


def _a_first(queue_ms: float) -> dict[str, Any]:
    """A's first request: taken 39.4 s into B's hold, dispatched `queue_ms` later."""
    ended_s = 57.133 + 39.4 + queue_ms / 1000 + 1.242
    return {
        "event.name": "inference.request",
        "operation": "synthesize",
        "session_id": _A,
        "outcome": "success",
        "queue_ms": queue_ms,
        "duration_ms": 1242.0,
        "timestamp": f"2026-11-19T13:{27 + int(ended_s // 60):02d}:{ended_s % 60:06.3f}+00:00",
    }


_B_DEADLINE: Final = {"event.name": "voice.reply_artifact_deadline", "session_id": _B}


def _at_s(seconds: float) -> str:
    """A log timestamp `seconds` after B's hold began."""
    at = 57.133 + seconds
    return f"2026-11-19T13:{27 + int(at // 60):02d}:{at % 60:06.3f}+00:00"


def _wedged(at_s: float) -> dict[str, Any]:
    return {"event.name": "inference.wedged", "timestamp": _at_s(at_s)}


def _a_request(outcome: str, at_s: float) -> dict[str, Any]:
    return {
        "event.name": "inference.request",
        "operation": "synthesize",
        "session_id": _A,
        "outcome": outcome,
        "queue_ms": 1000.0,
        "duration_ms": 0.0,
        "timestamp": _at_s(at_s),
    }


def _a_deadline(at_s: float) -> dict[str, Any]:
    return {
        "event.name": "voice.reply_artifact_deadline",
        "session_id": _A,
        "timestamp": _at_s(at_s),
    }


def _judge(**overrides: Any) -> Any:
    given: dict[str, Any] = {
        "wedged": [],
        "stall": _stall(),
        "b_deadlines": [_B_DEADLINE],
        "a_first": _a_first(22_004.0),
        "a_deadlines": [],
        "a_requests": [],
    } | overrides
    given.setdefault("archive_window", [*given["wedged"], *given["a_requests"]])
    return carrier._unmet_precondition(**given)  # pyright: ignore[reportPrivateUsage]


def _void_on(unmet: Any, pending: dict[str, bool]) -> None:
    carrier._void_on(unmet, pending, {"a_session": _A})  # pyright: ignore[reportPrivateUsage]


def test_a_run_whose_preconditions_all_hold_goes_on_to_be_judged() -> None:
    """Positive witness for the voids below: the same records, met, void nothing."""
    unmet = _judge()

    assert unmet is None, unmet
    _void_on(unmet, dict(_ALL_HELD))


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"a_first": _a_first(18_901.129)}, "queued 18901.129 ms, under 19000.0 ms"),
        ({"wedged": [_wedged(50.0)]}, "judged wedged"),
        ({"stall": _stall(queued_behind_at_s=None)}, "not queued_behind once"),
        ({"stall": _stall()[:2]}, "not queued_behind once"),
        ({"b_deadlines": []}, "B's own deadline never fired"),
        ({"a_first": None}, "never reached the inference service"),
        ({"stall": _stall(queued_behind_at_s=70.0)}, "queued inside B's hold"),
    ],
    ids=[
        "queued-under-the-floor",
        "wedged",
        "nothing-queued-behind",
        "never-ended",
        "no-deadline-witness",
        "a-never-asked",
        "queued-after-the-hold",
    ],
)
def test_an_unmet_precondition_voids_the_run(
    overrides: dict[str, Any], reason: str
) -> None:
    """Window: the carrier's judgement over one run's records, every gated conjunct true.

    Reddening value: an `AssertionError` (a RED, as at e481663, where each
    precondition was an `assert`), or no failure at all. Mutation: `_void_on`
    raises its reason as an assertion -> RED here.
    """
    unmet = _judge(**overrides)

    assert unmet is not None, "the precondition was not noticed"
    assert reason in unmet.reason, unmet.reason
    with pytest.raises(pytest.fail.Exception) as ended:
        _void_on(unmet, dict(_ALL_HELD))
    declaration = declaration_of(ended.value)
    assert declaration is not None, f"not a declared void: {ended.value}"


def test_a_false_gated_conjunct_the_precondition_does_not_explain_is_still_a_red() -> (
    None
):
    """A short queue does not explain a deadline for A: that run is RED, not VOID.

    Reddening value: a declared void for a run whose product claim already failed.
    """
    unmet = _judge(a_first=_a_first(18_901.129))

    with pytest.raises(AssertionError, match="RED, not") as red:
        _void_on(unmet, _ALL_HELD | {"no_deadline_for_my_answer": False})
    assert declaration_of(red.value) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"a_first": None},
        {"stall": _stall(queued_behind_at_s=None)},
        {"stall": _stall()[:-1]},
    ],
    ids=["a-never-asked", "lane-capped-and-freed", "no-end-witness"],
)
def test_missing_stimulus_evidence_does_not_explain_an_unarchived_answer(
    overrides: dict[str, Any],
) -> None:
    """Judge the complete carrier window, after its archive ceiling elapsed.

    RED: an archive failure becomes VOID solely because a request or stall
    witness is missing. A capped hold returned, so it did not strand the lane.
    """
    if "stall" in overrides and overrides["stall"][-1]["outcome"] == "ended":
        overrides["stall"][-1] = overrides["stall"][-1] | {"outcome": "capped"}
    unmet = _judge(**overrides)

    assert unmet is not None
    with pytest.raises((AssertionError, pytest.fail.Exception)) as red:
        _void_on(unmet, _ALL_HELD | {"reply_audio_archived": False})
    assert declaration_of(red.value) is None, (
        f"archive failure was hidden as VOID: {red.value}"
    )
    assert "RED, not" in str(red.value)
    assert "reply_audio_archived" in str(red.value)


def test_a_replaced_service_explains_every_conjunct_it_took_down() -> None:
    """A service replaced mid-stimulus accounts for what followed it: A's request it
    ended, the deadline and the cancel after it, and the missing archive. VOID."""
    unmet = _judge(
        wedged=[_wedged(50.0)],
        a_requests=[_a_request("wedged", 50.1), _a_request("cancelled", 51.0)],
        a_deadlines=[_a_deadline(52.0)],
    )

    with pytest.raises(pytest.fail.Exception) as ended:
        _void_on(unmet, dict.fromkeys(_ALL_HELD, False))
    assert declaration_of(ended.value) is not None


@pytest.mark.parametrize(
    "known_at_close", [0, 1, 2],
    ids=["before-verdict", "before-request-ending", "both-witnessed"],
)
def test_only_a_wedge_witnessed_before_archive_closure_explains_missing_audio(
    known_at_close: int, tmp_path: Path,
) -> None:
    """Read the actual byte-bounded prefix, then the completed absence tail.

    A verdict/request first seen in the tail cannot excuse an archive failure
    already earned. A verdict and request both witnessed before closure can.
    """
    path = tmp_path / "server.log"
    evidence = [_wedged(50.0), _a_request("wedged", 50.1)]
    path.write_text("".join(json.dumps(r) + "\n" for r in evidence[:known_at_close]))
    closed = log_offset(path)
    with path.open("a") as log:
        log.writelines(json.dumps(r) + "\n" for r in evidence[known_at_close:])
    prefix, complete = records(path, end=closed), records(path)
    assert len(prefix) == known_at_close
    assert complete == evidence
    unmet = _judge(
        wedged=complete[:1], a_requests=complete[1:], archive_window=prefix
    )

    with pytest.raises((AssertionError, pytest.fail.Exception)) as ended:
        _void_on(unmet, _ALL_HELD | {"reply_audio_archived": False})
    if known_at_close == 2:
        assert declaration_of(ended.value) is not None
    else:
        assert declaration_of(ended.value) is None, (
            f"archive failure hidden by tail-only wedge: {ended.value}"
        )
        assert "reply_audio_archived" in str(ended.value)


def test_archive_closure_does_not_absorb_a_tail_arriving_after_its_last_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tail arrives during the decisive timeout check, before helper return."""
    path = tmp_path / "server.log"
    path.write_text("")
    calls: list[bool] = []
    closed: list[int] = []

    def clock() -> float:
        if not calls:
            calls.append(True)
            return 0.0
        path.write_text(json.dumps(_wedged(50.0)) + "\n")
        return 1.0

    monkeypatch.setattr(inference_fault, "time", SimpleNamespace(monotonic=clock))
    assert inference_fault.first_record(
        path, 0, lambda _record: False, 1.0, on_close=closed.append
    ) is None
    assert len(closed) == 1
    assert records(path), "tail append did not reach the captured file"
    assert records(path, end=closed[0]) == [], "archive closure absorbed tail evidence"


@pytest.mark.parametrize(
    ("records", "failed"),
    [
        (
            {
                "a_deadlines": [_a_deadline(45.0)],
                "a_requests": [_a_request("wedged", 50.1)],
            },
            "no_deadline_for_my_answer",
        ),
        (
            {"a_requests": [_a_request("cancelled", 45.0), _a_request("wedged", 50.1)]},
            "no_request_cancelled",
        ),
        (
            {"a_deadlines": [_a_deadline(52.0)], "a_requests": []},
            "no_deadline_for_my_answer",
        ),
        ({"a_requests": []}, "reply_audio_archived"),
    ],
    ids=[
        "a-deadline-before-the-wedge",
        "a-cancel-before-the-wedge",
        "a-deadline-after-a-wedge-that-ended-none-of-its-requests",
        "unarchived-with-no-request-the-wedge-ended",
    ],
)
def test_a_later_wedge_does_not_void_what_my_answer_had_already_lost(
    records: dict[str, Any], failed: str
) -> None:
    """Addendum 3 item 11: a wedge explains only the failures it caused.

    Window: the carrier's judgement over one run's records, the service judged
    wedged 50 s into B's hold. Reddening value: a declared VOID for a run whose
    answer was expired or cancelled before the verdict, or by nothing the verdict
    ended (before this: any `inference.wedged` in the window voided all three
    conjuncts). Mutation: the wedge explains every conjunct again.
    """
    unmet = _judge(wedged=[_wedged(50.0)], **records)

    assert unmet is not None
    assert failed not in unmet.explains, unmet.explains
    with pytest.raises(AssertionError, match="RED, not") as red:
        _void_on(unmet, _ALL_HELD | {failed: False})
    assert declaration_of(red.value) is None
