"""Readiness never claims the speech models while their process cannot answer.

AC-16: `/ready` MUST NOT report models ready while any model a first turn needs
is unloaded. Every first turn is heard and spoken by the inference service, a
process of its own, so the speech models are only as ready as it is. The other
e2e carrier reads `/ready` once on a server its fixture already waited warm, so
the service is warm whenever it looks and the `models` line's own guard on the
service (`_settled_model_warmth`) is never what decides its answer.

**Topology (real e2e).** `supervised_fault_server`: the image's supervisor over
the real-pipeline server, its real inference service and its real conversation
workers, with the shipped liveness: `hello` every 2 s, 5 s to answer, killed
after three misses in a row.

**Fault.** `/api/testing/inference-stall-fault` (`THERAPY_E2E_STALL_FAULT=1`
only) holds the GIL on the service's loop in `usleep` for 40 s, past the
2 + 3 x 5 s the supervisor takes to kill it. The kill cuts the hold short
(`502 inference_lost`) and the replacement reads both speech models in again.

**Observation window (G-17).** `/ready` is sampled from before the hold until it
reads ready again, one request at a time, 0.1 s apart. The window opens at the
first response whose `inference` line reports the supervisor's first declared
miss (`unresponsive`, then `restarting` once it has killed) and runs to the first
later response whose `inference` line is `ready` again, i.e. the supervisor
accepted a warm `hello`. The opening response is excluded: the handler reads
`models` before `inference`, off the loop, so it can straddle the declaration;
every later response was asked after the loop step that made it had finished.
From the hold's start to the first declared miss (up to 2 + 5 s) the server has
no evidence, and AC-16 cannot ask it to report what it cannot know.

Inside the window there are two phases. Until the kill the models sit in a
process that cannot answer, and a first turn would wait on them as on unloaded
ones. From the kill until the replacement is warm they are unloaded, which is
AC-16's own wording. The window must reach the second phase.

**Ready again.** From the window's end, the first response with `inference`,
`models` and `tts` all `ready` is followed at once, on the sampling thread, by a
real `hello` on a connection of its own. That hello must be warm and come from
the replacement.

**Pass.** No response inside the window says `models: ready`, none says
`tts: ready`, and the ready-again hello is warm, from a new pid. `voice` is the
main process's voice gateway (`_voice_gateway is not None`). It holds no model
and an inference outage leaves it alone, so it is recorded but never judged.
`workers` is recorded as a witness: the `models` line also needs every worker
ready, so a window in which they were not is blind to the inference guard.

**Reddening values (G-8), printed before any assertion:** every change of the
sampled lines, the window's samples by phase and line, the offending samples,
the hold's status and body, both hellos, and every `inference.unresponsive` in
the log. G-14: disable `_settled_model_warmth`'s `if not _inference_warm:` guard
and `models` reads ready through the whole window while `tts` stays unavailable.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final

import pytest

from tests.suites.e2e.inference_fault import (
    hold_the_inference_loop,
    inference_hello,
    readiness,
    records,
)
from tests.utils.gate_marker import print_gate_assertion

pytestmark = pytest.mark.e2e

#: The contract under test, spelled here rather than imported from what it judges.
_UNRESPONSIVE_EVENT: Final = "inference.unresponsive"
_HOLD_EVENT: Final = "inference.stall_fault"
#: The `inference` line from a warm child's first missed `hello` until one is warm.
_CANNOT_ANSWER: Final = frozenset({"unresponsive", "restarting"})

#: Past the shipped budget (2 s + 3 x 5 s) with room to spare, inside the route's cap.
_HOLD_S: Final = 40.0
#: The sampler's cadence between sequential requests; nothing waits on it for state.
_SAMPLE_PERIOD_S: Final = 0.1
#: An earlier node on this session-scoped server may still be settling.
_SETTLED_CEILING_S: Final = 60.0
#: The replacement reads every speech model in again.
_RECOVERY_CEILING_S: Final = 180.0
_SHOWN: Final = 5

_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-16",
    "models-never-ready-while-inference-cannot-answer",
    start=(
        "the first /ready response after the hold whose inference line is a "
        "declared miss (unresponsive|restarting); that response excluded"
    ),
    end=(
        "the first later /ready response whose inference line is ready, then the "
        "first ready-again response and one real hello"
    ),
)


@dataclass(frozen=True, slots=True)
class _Sample:
    """One `/ready` response's lines, `unreachable` where it did not answer."""

    index: int
    armed: bool
    inference: str
    models: str
    tts: str
    voice: str
    workers: str

    @property
    def settled(self) -> bool:
        return all(
            line == "ready"
            for line in (self.inference, self.models, self.tts, self.workers)
        )

    @property
    def ready_again(self) -> bool:
        return self.inference == self.models == self.tts == "ready"

    def lines(self) -> dict[str, str]:
        return {
            "inference": self.inference,
            "models": self.models,
            "tts": self.tts,
            "voice": self.voice,
            "workers": self.workers,
        }


class _ReadinessSampler(threading.Thread):
    """`/ready`, one request at a time, until it reads ready again after an outage.

    The first response that does is followed at once, on this thread, by a real
    `hello` to the service: no other request comes between the claim and its check.
    """

    def __init__(self, server: str) -> None:
        super().__init__(name="ac16-readiness-sampler", daemon=True)
        self._server = server
        self._armed = threading.Event()
        self._stopped = threading.Event()
        self._observed = threading.Condition()
        self._opened = False
        self.samples: list[_Sample] = []
        self.hello_after_ready: dict[str, Any] | None = None
        self.hello_failure: str | None = None
        self.finished = False

    def arm(self) -> None:
        """Count every response asked from now on as asked after the hold began."""
        self._armed.set()

    def run(self) -> None:
        try:
            while not self._stopped.is_set():
                sample = self._sample()
                with self._observed:
                    self.samples.append(sample)
                    if sample.armed and sample.inference in _CANNOT_ANSWER:
                        self._opened = True
                    done = self._opened and sample.ready_again
                    self._observed.notify_all()
                if done:
                    self._ask_hello()
                    return
                self._stopped.wait(_SAMPLE_PERIOD_S)
        finally:
            with self._observed:
                self.finished = True
                self._observed.notify_all()

    def _sample(self) -> _Sample:
        armed = self._armed.is_set()
        try:
            checks = readiness(self._server)
        except (OSError, ValueError):
            checks = {}

        def line(name: str) -> str:
            return str(checks.get(name, "unreachable"))

        return _Sample(
            index=len(self.samples),
            armed=armed,
            inference=line("inference"),
            models=line("models"),
            tts=line("tts"),
            voice=line("voice"),
            workers=line("workers"),
        )

    def _ask_hello(self) -> None:
        try:
            hello = inference_hello(self._server)
        except (OSError, ValueError) as exc:
            with self._observed:
                self.hello_failure = f"{type(exc).__name__}: {exc}"
            return
        with self._observed:
            self.hello_after_ready = hello

    def wait_until_settled(self, ceiling_s: float) -> bool:
        """Whether the latest response read every line ready within `ceiling_s`."""

        def settled() -> bool:
            return bool(self.samples) and self.samples[-1].settled

        with self._observed:
            self._observed.wait_for(lambda: self.finished or settled(), ceiling_s)
            return settled()

    def wait_until_finished(self, ceiling_s: float) -> bool:
        with self._observed:
            return self._observed.wait_for(lambda: self.finished, ceiling_s)

    def stop(self) -> None:
        self._stopped.set()
        self.join(timeout=15)


def _log_offset(path: Path) -> int:
    with path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        return log.tell()


def _changes(samples: list[_Sample]) -> list[tuple[int, dict[str, str]]]:
    """Each sample whose lines differ from the one before, with its index."""
    return [
        (sample.index, sample.lines())
        for position, sample in enumerate(samples)
        if position == 0 or samples[position - 1].lines() != sample.lines()
    ]


def _shown(samples: list[_Sample]) -> list[dict[str, str]]:
    """The first few of `samples`, each with its index."""
    return [
        sample.lines() | {"index": str(sample.index)} for sample in samples[:_SHOWN]
    ]


def _by_phase(samples: list[_Sample], line: str) -> dict[str, int]:
    """How many of `samples` read `line` ready, per `inference` phase."""
    return {
        phase: sum(
            1
            for sample in samples
            if sample.inference == phase and getattr(sample, line) == "ready"
        )
        for phase in sorted(_CANNOT_ANSWER)
    }


def test_ready_never_claims_the_speech_models_while_the_inference_service_cannot_answer(
    supervised_fault_server: str,
    supervised_fault_server_log_path: Path,
) -> None:
    server = supervised_fault_server
    log_path = supervised_fault_server_log_path
    assert log_path.exists(), f"the supervised server's log is not at {log_path}"

    sampler = _ReadinessSampler(server)
    sampler.start()
    try:
        settled = sampler.wait_until_settled(_SETTLED_CEILING_S)
        assert settled, (
            "the server never read inference, models, tts and workers ready before "
            f"the hold, so there was no claim to hold it to: "
            f"{_changes(list(sampler.samples))}"
        )
        before = inference_hello(server)
        held_pid = int(before["pid"])
        assert before["warm"] is True, (
            f"the service was not warm to begin with: {before}"
        )
        log_start = _log_offset(log_path)
        sampler.arm()
        status, body = hold_the_inference_loop(server, "sleeping", _HOLD_S)
        sampler.wait_until_finished(_RECOVERY_CEILING_S)
    finally:
        sampler.stop()

    samples = list(sampler.samples)
    hello = sampler.hello_after_ready
    opening = next(
        (s.index for s in samples if s.armed and s.inference in _CANNOT_ANSWER), None
    )
    closing = (
        None
        if opening is None
        else next(
            (s.index for s in samples[opening + 1 :] if s.inference == "ready"), None
        )
    )
    inside = (
        []
        if opening is None
        else samples[opening + 1 : len(samples) if closing is None else closing]
    )
    ready_again = (
        None
        if closing is None
        else next((s for s in samples[closing:] if s.ready_again), None)
    )
    restarting = [s for s in inside if s.inference == "restarting"]
    models_claimed = [s for s in inside if s.models == "ready"]
    tts_claimed = [s for s in inside if s.tts == "ready"]
    window = records(log_path, log_start)
    liveness = [
        (r.get("outcome"), r.get("count"), r.get("duration_ms"))
        for r in window
        if r.get("event.name") == _UNRESPONSIVE_EVENT
    ]
    witnesses = [
        (r.get("outcome"), r.get("service.instance.id"), r.get("monotonic_ns"))
        for r in window
        if r.get("event.name") == _HOLD_EVENT
    ]
    inside_lines = {
        line: sorted({getattr(s, line) for s in inside})
        for line in ("inference", "models", "tts", "voice", "workers")
    }

    print(f"[readiness] changes={_changes(samples)}")
    print(
        f"[readiness] samples={len(samples)} opening={opening} closing={closing} "
        f"inside={len(inside)} restarting={len(restarting)} lines={inside_lines}"
    )
    print(
        f"[readiness] models_ready_inside={_by_phase(inside, 'models')} "
        f"first={_shown(models_claimed)}"
    )
    print(
        f"[readiness] tts_ready_inside={_by_phase(inside, 'tts')} "
        f"first={_shown(tts_claimed)}"
    )
    print(f"[readiness] hold status={status} body={json.dumps(body)[:500]}")
    print(f"[readiness] witnesses={witnesses} liveness={liveness}")
    print(
        f"[readiness] held_pid={held_pid} before={before} "
        f"ready_again={None if ready_again is None else ready_again.lines()} "
        f"hello_after_ready={hello} hello_failure={sampler.hello_failure}"
    )

    conjuncts = {
        "inference_outage_declared": opening is not None,
        "outage_spanned_the_replacement": bool(restarting),
        "inference_warm_again": closing is not None and ready_again is not None,
        "models_never_ready_while_inference_cannot_answer": not models_claimed,
        "tts_never_ready_while_inference_cannot_answer": not tts_claimed,
        "ready_again_with_a_warm_replacement_hello": (
            hello is not None
            and hello.get("warm") is True
            and hello.get("pid") not in (None, held_pid)
        ),
    }
    _print_gate_assertion(
        conjuncts,
        measured={
            "samples": len(samples),
            "opening_index": opening,
            "closing_index": closing,
            "inside": len(inside),
            "inside_restarting": len(restarting),
            "inside_lines": inside_lines,
            "models_ready_inside": _by_phase(inside, "models"),
            "tts_ready_inside": _by_phase(inside, "tts"),
            "ready_again": None if ready_again is None else ready_again.lines(),
            "hello_after_ready": hello,
            "hello_failure": sampler.hello_failure,
            "hold": {"status": status, "body": body},
            "liveness": liveness,
        },
        witness={
            "server": server,
            "held_pid": held_pid,
            "workers_ready_inside_the_outage": bool(inside)
            and all(s.workers == "ready" for s in inside),
        },
    )

    assert conjuncts["inference_outage_declared"], (
        "readiness never reported the inference service's declared miss after the "
        f"hold (status {status}, {body}), so nothing was sampled while it could not "
        "answer — window blind, refuse the green"
    )
    assert conjuncts["outage_spanned_the_replacement"], (
        "the window never reached `inference: restarting`, so the phase in which the "
        "speech models are unloaded was never sampled — window blind, refuse the "
        f"green: {_changes(samples)}"
    )
    assert conjuncts["inference_warm_again"], (
        f"readiness did not read inference, models and tts ready within "
        f"{_RECOVERY_CEILING_S} s of the hold, so the window never closed: "
        f"{_changes(samples)}"
    )
    assert conjuncts["models_never_ready_while_inference_cannot_answer"], (
        f"/ready reported models: ready in {len(models_claimed)} of {len(inside)} "
        "responses while the inference service could not answer — a first turn "
        "admitted on that claim waits on speech models that are frozen or not "
        f"loaded at all, which AC-16 forbids: {_by_phase(inside, 'models')}, first "
        f"{_shown(models_claimed)}"
    )
    assert conjuncts["tts_never_ready_while_inference_cannot_answer"], (
        f"/ready reported tts: ready in {len(tts_claimed)} of {len(inside)} "
        "responses while the inference service could not answer, which AC-16 "
        f"forbids: {_by_phase(inside, 'tts')}, first "
        f"{_shown(tts_claimed)}"
    )
    assert conjuncts["ready_again_with_a_warm_replacement_hello"], (
        "readiness read ready again, but the hello asked right after it was not warm "
        f"from a replacement of pid {held_pid}: {hello} {sampler.hello_failure}"
    )
