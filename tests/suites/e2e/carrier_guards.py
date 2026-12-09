"""Observation bounds and causal oracles, separate from hard carrier budgets."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from urllib.error import URLError

from therapy.voice.recovery_policy import (
    accepted_reply_observation_s,
    delegated_recording_observation_s,
)
from therapy.voice.recovery_policy import (
    recognized_reply_observation_s as recognized_reply_observation_s,
)

type Record = Mapping[str, object]


def _names_turn(row: Record, turn: str) -> bool:
    turn_ids = row.get("turn_ids")
    return isinstance(turn_ids, str) and turn in turn_ids.split(",")


def death_released_turn(row: Record, *, peer: str, turn: str) -> bool:
    """Match the committed death-release receipt for the original peer and turn."""
    return (
        row.get("event.name") == "voice.recovery"
        and row.get("operation") == "death_release"
        and row.get("outcome") == "released"
        and row.get("pc_id") == peer
        and _names_turn(row, turn)
    )


def worker_kill_observed(row: Record, *, victim: Record) -> bool:
    """Match main's actual SIGKILL exit observation for the exact child."""
    return (
        row.get("event.name") == "worker.process_exited"
        and row.get("operation") == "reap"
        and row.get("outcome") == "killed"
        and all(key in victim and row.get(key) == victim[key] for key in ("pid", "index", "incarnation"))
    )


def successor_claimed_turn(
    row: Record, *, session: str, turn: str, previous_peer: str, victim: Record,
) -> bool:
    """Match a different peer's durable claim report, not a model attempt."""
    peer = row.get("pc_id")
    incarnation = row.get("incarnation")
    return (
        row.get("event.name") == "voice.intake_claimed"
        and row.get("operation") == "dispatch"
        and row.get("outcome") == "claimed"
        and row.get("session_id") == session
        and isinstance(peer, str) and bool(peer) and peer != previous_peer
        and isinstance(incarnation, str) and incarnation != victim.get("incarnation")
        and _names_turn(row, turn)
    )


def check_worker_death_order(*, exited: int, released: int, claimed: int) -> None:
    """Require append order inside the caller's fresh pre-kill file cut."""
    assert exited < released, "main released U before it observed the child's exit"
    assert released < claimed, "a successor claimed U before the death release"


def armed_batch_boundary(row: Record, session: str) -> str | None:
    """Distinguish a decode failure from reaching the actual synthesis stimulus."""
    if row.get("event.name") == "inference.wedged" and row.get("operation") == "transcribe":
        return "decode_exhausted_before_synthesis"
    if (
        row.get("event.name") == "inference.synthesis_stall"
        and row.get("session_id") == session and row.get("outcome") == "started"
    ):
        return "synthesis_hold_started"
    return None


def reply_observation_s(*, recordings: int = 1, recover: bool = True, voice: bool = False) -> float:
    """Observe this many serialized replies from the relevant recording stage."""
    return recordings * accepted_reply_observation_s(recover=recover, voice=voice)


def model_start_observation_s() -> float:
    """Before generation, the accepted recording must first file its words."""
    return delegated_recording_observation_s()


def reply_observation_ms(*, voice: bool = False) -> int:
    return math.ceil(reply_observation_s(voice=voice) * 1000)


@dataclass(frozen=True, slots=True)
class FailedReturnEvidence:
    started: list[Record]
    cancelled: list[Record]
    claim_drops: list[Record]
    wedges: list[Record]


def failed_return_evidence(
    window: Sequence[Record], *, peer: str, session: str, turn: str
) -> FailedReturnEvidence:
    """Read A's own detach and U's claim; the caller excludes cleanup bytes."""
    own = [
        row for row in window if row.get("pc_id") == peer and row.get("session_id") == session
    ]
    detach = [row for row in own if row.get("event.name") == "voice.answer_detached"]

    def names_turn(row: Record) -> bool:
        turns = row.get("turn_ids")
        return row.get("turn_id") == turn or isinstance(turns, str) and turn in turns.split(",")

    return FailedReturnEvidence(
        started=[row for row in detach if row.get("outcome") == "started"],
        cancelled=[row for row in detach if row.get("outcome") == "cancelled"],
        claim_drops=[
            row for row in own
            if row.get("event.name") in {"voice.claim_ended", "voice.claim_lost"}
            and row.get("outcome") == "let_go" and names_turn(row)
        ],
        wedges=[row for row in window if row.get("event.name") == "inference.wedged"],
    )


@dataclass(frozen=True, slots=True)
class AnswerObservation:
    answered_at: float | None
    timeouts: int


def observe_answer_count(
    read: Callable[[float], int], count: int, *,
    deadline: float, request_s: float, poll_s: float,
    clock: Callable[[], float] = time.monotonic, wait: Callable[[float], None] = time.sleep,
    stop: Callable[[], bool] | None = None,
) -> AnswerObservation:
    """Separate a missed status read from delivery, without extending either window."""
    timeouts = 0
    while (remaining := deadline - clock()) > 0:
        if stop is not None and stop():
            break
        try:
            answer_count = read(min(remaining, request_s))
        except (TimeoutError, URLError) as exc:
            if isinstance(exc, URLError) and not isinstance(exc.reason, TimeoutError):
                raise
            timeouts += 1
        else:
            arrived = clock()
            if answer_count >= count and arrived <= deadline:
                return AnswerObservation(arrived, timeouts)
        if (remaining := deadline - clock()) > 0:
            wait(min(remaining, poll_s))
    return AnswerObservation(None, timeouts)
