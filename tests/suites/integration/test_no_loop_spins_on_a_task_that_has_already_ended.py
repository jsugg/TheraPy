"""A loop waiting on a task that has already ended must still let go of the loop.

C8. Python 3.12 completes `gather` at once when every child is already done, and
awaiting a done future does not yield (`asyncio.tasks.gather`,
`asyncio.futures.Future.__await__`). A loop that waits on such a task, and whose
condition only a done callback or that task's own `finally` clears, re-reads the
same state forever while holding the event loop: nothing else runs, so nothing
ever clears it.

Each scenario runs in a fresh interpreter. A spin holds the loop, so no in-loop
timeout can fire; the parent bounds the child and kills it. Every scenario reports
its precondition before the call under test, so a kill after it is the spin and a
kill before it is a setup hole.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from pipecat.processors.frame_processor import FrameProcessor

from tests.suites.integration.test_pipecat_runtime import FakeRequestHandler
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.runtime import Connection, PipecatVoiceGateway
from therapy.voice.contracts import SessionTarget, WebRTCOffer
from therapy.voice.promotion import PromotesAtOnce, RetireLive, current_promotion

#: The child's whole life: imports (~7 s quiet), setup and the call, inside the
#: lane's 30 s per-test ceiling.
_CHILD_WITHIN_S = 25.0
#: What the call under test may take once its precondition holds.
_RETURNS_WITHIN_S = 1.0
_SETUP_WITHIN_S = 5.0
_REPORT = "C8-REPORT "
_ROOT = Path(__file__).resolve().parents[3]
_MODULE = ".".join(Path(__file__).resolve().relative_to(_ROOT).with_suffix("").parts)
_FRESH = SessionTarget(session_id=None, new_session=True)


def _report(**fields: object) -> None:
    """One line the parent reads even when this interpreter is killed after it."""
    print(_REPORT + json.dumps(fields), flush=True)


@dataclass(frozen=True)
class _Child:
    """What one scenario's interpreter said before it exited or was killed."""

    seen: dict[str, object]
    killed: bool
    returncode: int | None
    stderr_tail: str


def _text(output: str | bytes | None) -> str:
    if output is None:
        return ""
    return output.decode(errors="replace") if isinstance(output, bytes) else output


def _seen(stdout: str) -> dict[str, object]:
    seen: dict[str, object] = {}
    for line in stdout.splitlines():
        if line.startswith(_REPORT):
            seen.update(
                cast("dict[str, object]", json.loads(line.removeprefix(_REPORT)))
            )
    return seen


def _in_a_fresh_interpreter(scenario: str) -> _Child:
    """Run one scenario of this module in its own interpreter, killed at the bound."""
    code = (
        f"import asyncio\nfrom {_MODULE} import {scenario}\nasyncio.run({scenario}())\n"
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=_CHILD_WITHIN_S,
            check=False,
        )
    except subprocess.TimeoutExpired as expired:
        # `run` has killed and reaped it already; what it said so far comes as bytes.
        return _Child(
            _seen(_text(expired.stdout)), True, None, _text(expired.stderr)[-2000:]
        )
    return _Child(_seen(done.stdout), False, done.returncode, done.stderr[-2000:])


class _HoldsTheTakeover(PromotesAtOnce):
    """The in-process authority, holding a takeover at the live slot until let go."""

    def __init__(self) -> None:
        self.vacating = asyncio.Event()
        self.let_go = asyncio.Event()

    async def vacate(self, pc_id: str, retire: RetireLive) -> None:
        del pc_id
        self.vacating.set()
        await self.let_go.wait()
        await retire()


async def _commits(connection: Connection, target: SessionTarget) -> None:
    del connection, target
    control = current_promotion()
    assert control is not None
    await control.built()
    control.committed()
    await asyncio.Event().wait()


async def _shutdown_meets_a_takeover_ended_but_not_yet_told() -> None:
    authority = _HoldsTheTakeover()
    gateway = PipecatVoiceGateway(
        handler=FakeRequestHandler(),
        request_factory=lambda offer: offer,
        pipeline_runner=_commits,
        runner_reports_its_build=True,
        authority=authority,
        cancel_timeout=0.5,
    )
    answer = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
    await asyncio.wait_for(authority.vacating.wait(), _SETUP_WITHIN_S)
    taking_over = gateway._taking_over  # pyright: ignore[reportPrivateUsage]
    takeover = taking_over[answer.pc_id].takeover
    assert takeover is not None
    authority.let_go.set()
    # One turn: the takeover finishes in it, and queues `_takeover_ended` behind us.
    await asyncio.sleep(0)
    _report(
        takeover_done=takeover.done(), still_taking_over=answer.pc_id in taking_over
    )
    started = time.monotonic()
    await gateway._stop_all_that_is_still_starting()  # pyright: ignore[reportPrivateUsage]
    _report(stop_s=time.monotonic() - started)
    await gateway.close()


class _Provider(FrameProcessor):
    def __init__(self) -> None:
        pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]


async def _begin_meets_a_deadline_cancelled_before_it_ran() -> None:
    finalizer = pipeline._ForegroundReplyFinalizer(_Provider(), lambda: "en")  # pyright: ignore[reportPrivateUsage]
    assert await finalizer.begin()
    deadline = finalizer._deadline_task  # pyright: ignore[reportPrivateUsage]
    assert deadline is not None
    # What a CancelFrame, EndFrame or ErrorFrame does, before the deadline's first step.
    await finalizer._abort()  # pyright: ignore[reportPrivateUsage]
    await asyncio.wait({deadline}, timeout=_SETUP_WITHIN_S)
    _report(
        deadline_cancelled=deadline.cancelled(),
        deadline_still_held=finalizer._deadline_task is deadline,  # pyright: ignore[reportPrivateUsage]
    )
    started = time.monotonic()
    armed = await finalizer.begin()
    stop_s = time.monotonic() - started
    rearmed = finalizer._deadline_task  # pyright: ignore[reportPrivateUsage]
    _report(
        stop_s=stop_s,
        armed=armed,
        fresh_deadline=rearmed is not None and rearmed is not deadline,
    )
    await finalizer.close()


def test_shutdown_returns_past_a_takeover_that_ended_before_it_was_told() -> None:
    """C8a. Shutdown's pass meets a takeover that has finished, `_takeover_ended` not run.

    The state C7's hung `make test` reached in `close()`. Called directly, because
    `close()` yields first, which runs the callback and hides the state.
    Observation window (G-17): one fresh interpreter, killed at 25 s; inside it, one
    `_stop_all_that_is_still_starting` call, from the reported precondition to its
    return. Reddening value: killed with no `stop_s` (the spin), or `stop_s >= 1.0`.
    Mutation: drop the per-pass yield -> RED.
    """
    child = _in_a_fresh_interpreter(
        _shutdown_meets_a_takeover_ended_but_not_yet_told.__name__
    )

    print(
        f"[c8a] {child} reddening: killed at {_CHILD_WITHIN_S}s with no stop_s, "
        f"or stop_s >= {_RETURNS_WITHIN_S}"
    )
    assert child.seen.get("takeover_done") is True, f"never reached: {child}"
    assert child.seen.get("still_taking_over") is True, f"never reached: {child}"
    assert not child.killed, f"shutdown spun on an ended takeover: {child}"
    assert child.returncode == 0, f"the scenario failed: {child}"
    stop_s = child.seen.get("stop_s")
    assert isinstance(stop_s, float), f"no shutdown time: {child}"
    assert stop_s < _RETURNS_WITHIN_S, f"shutdown took {stop_s:.3f}s: {child}"


def test_begin_returns_past_a_deadline_cancelled_before_it_ran() -> None:
    """C8b. `begin()` meets a reply deadline cancelled before its first step.

    Such a task never runs its `finally`, so nothing clears `_deadline_task`.
    Observation window (G-17): one fresh interpreter, killed at 25 s; inside it, one
    `begin()` call, from the reported precondition to its return. Reddening value:
    killed with no `stop_s` (the spin), `stop_s >= 1.0`, or no fresh deadline armed.
    Mutation: drop the clearing of a finished deadline in `begin()` -> RED.
    """
    child = _in_a_fresh_interpreter(
        _begin_meets_a_deadline_cancelled_before_it_ran.__name__
    )

    print(
        f"[c8b] {child} reddening: killed at {_CHILD_WITHIN_S}s with no stop_s, "
        f"stop_s >= {_RETURNS_WITHIN_S}, or armed/fresh_deadline not True"
    )
    assert child.seen.get("deadline_cancelled") is True, f"never reached: {child}"
    assert child.seen.get("deadline_still_held") is True, f"never reached: {child}"
    assert not child.killed, f"begin() spun on a finished deadline: {child}"
    assert child.returncode == 0, f"the scenario failed: {child}"
    stop_s = child.seen.get("stop_s")
    assert isinstance(stop_s, float), f"no begin() time: {child}"
    assert stop_s < _RETURNS_WITHIN_S, f"begin() took {stop_s:.3f}s: {child}"
    assert child.seen.get("armed") is True, f"begin() armed nothing: {child}"
    assert child.seen.get("fresh_deadline") is True, f"no new deadline: {child}"
