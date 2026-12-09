"""My written answer reaches me whole after its worker dies storing it, with me away.

C3 Parts 6 and 7 (AC-7, AC-8, AC-10; spec C2 R33.1-2). Once my answer's words are
stored, no worker's death costs me them, makes the model answer again, or leaves the
answer half-published: whoever finishes it voices the stored words, and the store holds
it as one complete, playable, published answer, in my conversation, without main
restarting. I record U in conversation A and it is durably accepted; the worker
answering it is held at the case's boundary (a `test_seam held` naming U, A, the
process's incarnation and pid):

- `after_canonical_commit` (Part 6): the answer's words stored, its voice not yet
  synthesized (`hold_after_canonical_commit`). A recovery job in another worker voices
  the stored words.
- `before_audio_publication` (Part 7): its voice synthesized, before the fenced
  publication (`hold_before_audio_publication`). A recovery job synthesizes it again
  from the stored words.
- `after_audio_publication` (Part 7): its audio row committed, before the pipeline's next
  step (`hold_after_audio_publication`). Nothing is left to synthesize.
- `before_landing_report` (Part 7): complete in the store, before it is shown or its
  landing reported (`hold_before_landing_report`). Nothing is left to synthesize.

Then my page goes silent (its offers and hang-ups fail, as with no network) and hidden,
so it can neither reconnect nor say it left; it is never brought back. The worker holding
U is killed (SIGKILL through the container) and the seam let go everywhere alive.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). U was durably accepted; its
barrier was reached in a worker whose pid the barrier names; A then held exactly one
answer, already with its audio in the last two cases. No seam `released_by_timeout`, and
the dying process never let its barrier go before its kill.

**Observation window (G-17).** From the kill to U's intake reading `completed` with the
answer's audio served (<= 240 s where the voice must be made again, <= 60 s where it was
stored), every server record in it; then one read of the conversation, its audio and its
publications.
- `same_answer`: A holds one answer, with the id, words, language and modality it had
  before the kill. Reddening value: a second answer, or other words.
- `playable`: the app serves that answer's WAV, with frames. Reddening value: none.
- `no_new_attempt`: no reply attempt (`llm.attempt_started operation=reply`) after the
  kill for U or by a recovery job, beside the victim's own attempt for U before it (the
  positive witness). Reddening value: one.
- `completed_online`: U's intake reads `completed`, main never restarted. Reddening value:
  `processing` to the window's end (a split publication left to startup repair).
- `voiced_elsewhere` (first two): a recovery job for A started in another process and
  the answer's voice came. Reddening value: no job, or the answer never voiced.
- `audio_kept` (last two): the served WAV has the digest it had before the kill and no
  recovery job started for A. Reddening value: another digest, or a job.
- `published_once` (Part 7): the store holds exactly one publication in A, for that
  answer and U. Reddening value: none (no durable record at all), or two.

**RED at `c94112c`:** `after_audio_publication`: the intake stays `transcribed` (the
audio row and the completion are two commits, and the split is repaired only at
startup); every Part 7 case: no publication record exists. **Mutations (G-14):** a
recovery voices the stored reply through the model -> `no_new_attempt` RED
(`after_canonical_commit`); publication without the in-transaction completion and no
online repair -> `completed_online` RED (`after_audio_publication`); no publication row
-> `published_once` RED.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, Literal, cast

import pytest
from playwright.sync_api import CDPSession, Page

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    AnswerAudio,
    CleanupReleases,
    PageSilence,
    SeamName,
    answer_audio,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    say_one_turn,
    stored_conversation,
    voice_publications,
    void_carrier,
    wait_for_held,
    wait_until_accepted,
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import current_session_id, open_empty_conversation
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
#: U spoken, released, accepted and carried through a real decode and the capped
#: model's whole answer (and its voice, past the first case) on a shared box.
_HELD_WITHIN_S: Final = 180.0
#: The seam holds from before U is spoken through the kill.
_SEAM_DEADLINE_S: Final = 300.0
#: A respawn at worst, a job's start, and one real synthesis of the stored words.
_VOICED_WITHIN_S: Final = 240.0
#: Nothing is left to make: the store holds the answer whole, or never will online.
_STORED_WITHIN_S: Final = 60.0
_POLL_S: Final = 0.5
_CLAIM: Final = "my-written-answer-reaches-me-whole-after-its-worker-dies-storing-it"


@dataclass(frozen=True, slots=True)
class _Case:
    seam: SeamName
    part: Literal["C3-part6", "C3-part7"]
    #: The answer's voice is still to be made after the kill.
    voice_owed: bool


_CASES: Final[dict[str, _Case]] = {
    "after_canonical_commit": _Case(
        "hold_after_canonical_commit", "C3-part6", voice_owed=True
    ),
    "before_audio_publication": _Case(
        "hold_before_audio_publication", "C3-part7", voice_owed=True
    ),
    "after_audio_publication": _Case(
        "hold_after_audio_publication", "C3-part7", voice_owed=False
    ),
    "before_landing_report": _Case(
        "hold_before_landing_report", "C3-part7", voice_owed=False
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


def _answers(payload: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [row for row in _rows(payload, "turns") if row.get("role") == "assistant"]


def _identity(answer: Mapping[str, object]) -> dict[str, object]:
    return {key: answer.get(key) for key in ("id", "text", "language", "modality")}


def _intake_status(payload: Mapping[str, object], turn_id: str) -> object:
    statuses = [
        row.get("status")
        for row in _rows(payload, "voice_intakes")
        if row.get("turn_id") == turn_id
    ]
    return statuses[0] if len(statuses) == 1 else statuses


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


def _settled(server: str, session: str, turn: str, answer_id: int) -> bool:
    """U's intake is complete and its answer's voice is served."""
    stored = stored_conversation(server, session)
    return _intake_status(stored, turn) == "completed" and (
        answer_audio(server, session, answer_id) is not None
    )


def _wait_until(condition: Callable[[], bool], within_s: float) -> bool:
    """Whether `condition` held within `within_s`: a window read, never a raise."""
    deadline = time.monotonic() + within_s
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_S)
    return True


@pytest.mark.parametrize("case", list(_CASES))
def test_my_written_answer_reaches_me_whole_after_its_worker_dies_storing_it(
    case: str,
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    spec = _CASES[case]
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)
    gate = partial(print_gate_assertion, spec.part, f"{_CLAIM}:{case}")

    page = lifecycle_fault_pages()
    silence = PageSilence.install(page)
    open_empty_conversation(page, server)
    session_a = current_session_id(page)
    start_offset = log.stat().st_size
    witness: dict[str, object] = {"server": server, "session_a": session_a}
    visibility: CDPSession | None = None
    drive_seam(
        server, spec.seam, "arm", session_id=session_a, deadline_s=_SEAM_DEADLINE_S
    )
    released = False
    try:
        turn = say_one_turn(page)
        witness["u"] = turn
        wait_until_accepted(page, turn)
        held = wait_for_held(
            log,
            start_offset,
            spec.seam,
            within_s=_HELD_WITHIN_S,
            turn_id=turn,
            session_id=session_a,
        )
        if held is None or not held.get("incarnation"):
            void_carrier(
                f"{case}: U's answer never reached its boundary in a worker",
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
        before_answers = _answers(stored_conversation(server, session_a))
        if len(before_answers) != 1:
            void_carrier(
                f"{case}: A did not hold exactly one answer at the barrier",
                {"answers": before_answers} | witness,
                pending={},
                explains={},
            )
        (before,) = before_answers
        answer_id = cast(int, before["id"])
        audio_before: AnswerAudio | None = answer_audio(server, session_a, answer_id)
        if (audio_before is None) == (not spec.voice_owed):
            void_carrier(
                f"{case}: the answer's audio was not where the barrier puts it",
                {"answer": dict(before), "audio": audio_before} | witness,
                pending={},
                explains={},
            )
        silence.silence(True)
        visibility, witness["hidden_by"] = hide_page(page)
        witness["victim"] = {k: victim.get(k) for k in ("index", "pid", "incarnation")}
        kill_offset = log.stat().st_size
        _kill(cast(int, victim["pid"]))
        drive_seam(server, spec.seam, "release", session_id=session_a)
        released = True
        settled = _wait_until(
            lambda: _settled(server, session_a, turn, answer_id),
            _VOICED_WITHIN_S if spec.voice_owed else _STORED_WITHIN_S,
        )
    finally:
        if not released:
            cleanup.release(spec.seam, session_id=session_a)
        if visibility is not None:
            show_page(page, visibility)
    end_offset = log.stat().st_size

    window = records(log, start_offset, end_offset)
    after_the_kill = records(log, kill_offset, end_offset)
    if _named(window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}):
        void_carrier(
            f"{case}: a seam let go at its deadline",
            {"window": window[-40:]},
            pending={},
            explains={},
        )
    if let_go_before_its_death(window, held):
        void_carrier(
            "the barrier let go before the kill, so the kill was past its boundary",
            {"let_go": let_go_before_its_death(window, held)},
            pending={},
            explains={},
        )
    stored = stored_conversation(server, session_a)
    answers_after = _answers(stored)
    audio_after = answer_audio(server, session_a, answer_id)
    publications = voice_publications(server, session_a)
    jobs = _jobs(after_the_kill, session_a)
    job_peers = {str(job.get("pc_id")) for job in jobs}
    victim_instance = held.get("service.instance.id")
    attempts = _named(
        window, **{"event.name": "llm.attempt_started", "operation": "reply"}
    )
    victim_attempts = [
        record
        for record in attempts
        if record.get("turn_id") == turn
        and record.get("service.instance.id") == victim_instance
    ]
    new_attempts = [
        record
        for record in _named(
            after_the_kill,
            **{"event.name": "llm.attempt_started", "operation": "reply"},
        )
        if record.get("turn_id") == turn or str(record.get("pc_id")) in job_peers
    ]
    measured: dict[str, object] = {
        "settled": settled,
        "before": _identity(before),
        "after": [_identity(answer) for answer in answers_after],
        "intake": _intake_status(stored, turn),
        "audio_before": None if audio_before is None else audio_before.sha256,
        "audio_after": None
        if audio_after is None
        else {"sha256": audio_after.sha256, "frames": audio_after.frames},
        "publications": publications,
        "jobs": [
            {k: job.get(k) for k in ("pc_id", "service.instance.id", "timestamp")}
            for job in jobs
        ],
        "victim_attempts": len(victim_attempts),
        "new_attempts": [
            {k: r.get(k) for k in ("pc_id", "turn_id", "service.instance.id")}
            for r in new_attempts
        ],
    }
    print(f"[c3-part6-7:{case}] " + json.dumps(measured | witness, default=str))
    conjuncts: dict[str, bool] = {
        "same_answer": [_identity(answer) for answer in answers_after]
        == [_identity(before)],
        "playable": audio_after is not None and audio_after.frames > 0,
        "no_new_attempt": len(victim_attempts) == 1 and not new_attempts,
        "completed_online": _intake_status(stored, turn) == "completed",
    }
    if spec.voice_owed:
        conjuncts["voiced_elsewhere"] = settled and any(
            job.get("service.instance.id") != victim_instance for job in jobs
        )
    else:
        conjuncts["audio_kept"] = (
            audio_before is not None
            and audio_after is not None
            and audio_after.sha256 == audio_before.sha256
            and not jobs
        )
    if spec.part == "C3-part7":
        conjuncts["published_once"] = publications is not None and [
            (row.get("assistant_turn_id"), row.get("client_turn_ids"))
            for row in publications
        ] == [(answer_id, [turn])]
    gate(
        conjuncts,
        start="the SIGKILL of the worker holding U's answer",
        end="U's intake completed with its answer's audio served, or the window's end",
        measured=measured,
        witness=witness,
    )
    for name, passed in conjuncts.items():
        assert passed, f"{case}: {name} is false: {measured!r}"
    cleanup.judge()
