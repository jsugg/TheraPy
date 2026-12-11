"""Test-only fault: freeze the inference service's loop with the GIL held.

AC-15 for the second loop. The supervisor's out-of-process stall dump and the
server's liveness check both target an inference loop frozen by native code
that holds the GIL; this is that failure on demand. It is the server fault's
two native holds (`therapy.server.stall_fault`), run on this service's loop
thread from frames named for this service, so a dump that names one can only
have read this process.

The same switch slows one reply instead (`SynthesisStall`): the next live batch
of a named conversation runs its real synthesis, then keeps the synthesis thread
until its cancel arrives and a little longer, while the loop stays free to answer
that cancel — a batch still executing when its reply's artifact deadline cancels
it, that then returns.

Performed only when `THERAPY_E2E_STALL_FAULT=1`; otherwise the frame is refused
and nothing is held. The switch is read from a leaf (`fault_switch`): the server
module, and FastAPI with it, is imported only to perform a hold, never to refuse
one. Each hold logs `CLOCK_MONOTONIC` witnesses at start and end, the clock the
supervisor's dump records use.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Final

from therapy.inference.fault_switch import stall_faults_enabled
from therapy.inference.protocol import MAX_STALL_FAULT_S, StallFaultKind
from therapy.observability.logging import emit_event

STALL_FAULT_EVENT: Final = "inference.stall_fault"
SYNTHESIS_STALL_EVENT: Final = "inference.synthesis_stall"


def inference_held_in_c_sleeping(seconds: float) -> int:
    """Block in C on the service's loop thread with the GIL held."""
    from therapy.server.stall_fault import held_in_c_sleeping

    return held_in_c_sleeping(seconds)


def inference_held_in_c_on_cpu(seconds: float, rate: float) -> int:
    """Compute in C on the service's loop thread with the GIL held."""
    from therapy.server.stall_fault import held_in_c_on_cpu

    return held_in_c_on_cpu(seconds, rate)


class SynthesisStall:
    """One conversation's armed slow batch: held after its synthesis until its cancel.

    The batch runs its real synthesis, then keeps the synthesis thread until the
    service hands it the cancel for its request (`cancel`, from the loop), and
    returns `after_cancel_s` later with the audio it made — so the cancel always
    finds it executing, however long the reply waited before the batch began.
    `MAX_STALL_FAULT_S` bounds a hold whose cancel never comes. Every step logs a
    `CLOCK_MONOTONIC` witness: `started`, `cancelled`, then `ended` (or `capped`).

    With `queued_behind_s` it also returns no sooner than that long after another
    conversation's request queued behind it (`queued_behind`, witnessed once): how
    long that request waits is then the hold's own, wherever in the hold it came.
    """

    def __init__(
        self,
        session_id: str,
        after_cancel_s: float,
        queued_behind_s: float | None = None,
    ) -> None:
        self.session_id = session_id
        self._after_cancel_s = after_cancel_s
        self._cancelled = threading.Event()
        self._queued_behind_s = queued_behind_s
        self._queued_behind = threading.Event()
        self._queued_behind_at = 0.0

    def cancel(self) -> None:
        """The service received this batch's cancel; called on the loop thread."""
        if self._cancelled.is_set():
            return
        self._witness("cancelled", time.monotonic_ns())
        self._cancelled.set()

    def queued_behind(self) -> None:
        """Another conversation's request queued while this batch holds the lane;
        called on the loop thread."""
        if self._queued_behind_s is None or self._queued_behind.is_set():
            return
        self._queued_behind_at = time.monotonic()
        self._witness("queued_behind", time.monotonic_ns())
        self._queued_behind.set()

    def synthesize_then_hold[T](
        self, synthesize: Callable[[object], T], batch: object
    ) -> T:
        """Run one real batch, then hold it; called in the synthesis thread."""
        result = synthesize(batch)
        started_ns = time.monotonic_ns()
        self._witness("started", started_ns)
        give_up_at = time.monotonic() + MAX_STALL_FAULT_S
        held = self._cancelled.wait(MAX_STALL_FAULT_S)
        if held:
            time.sleep(self._after_cancel_s)
        if held and self._queued_behind_s is not None:
            held = self._queued_behind.wait(max(0.0, give_up_at - time.monotonic()))
            if held:
                until = self._queued_behind_at + self._queued_behind_s
                time.sleep(max(0.0, until - time.monotonic()))
        ended_ns = time.monotonic_ns()
        self._witness(
            "ended" if held else "capped",
            ended_ns,
            duration_ms=(ended_ns - started_ns) / 1e6,
        )
        return result

    def _witness(
        self, outcome: str, monotonic_ns: int, *, duration_ms: float | None = None
    ) -> None:
        emit_event(
            SYNTHESIS_STALL_EVENT,
            severity=logging.WARNING,
            component="inference",
            operation="synthesis_stall",
            outcome=outcome,
            session_id=self.session_id,
            duration_ms=duration_ms,
            monotonic_ns=monotonic_ns,
        )


def hold_the_loop(kind: StallFaultKind, seconds: float) -> dict[str, object] | None:
    """Hold the calling (loop) thread; its witnesses, or `None` when switched off."""
    if not stall_faults_enabled():
        return None
    from therapy.server import stall_fault as server_fault

    hold: Callable[[float], int]
    if kind == "sleeping":
        hold = inference_held_in_c_sleeping
        held_in = inference_held_in_c_sleeping.__name__
    else:
        # Calibrated before the start witness: no timed round runs inside the hold.
        hold = functools.partial(
            inference_held_in_c_on_cpu, rate=server_fault.items_per_second()
        )
        held_in = inference_held_in_c_on_cpu.__name__
    started_ns = time.monotonic_ns()
    emit_event(
        STALL_FAULT_EVENT,
        severity=logging.WARNING,
        component="inference",
        operation="stall_fault",
        outcome="started",
        stalled_in=held_in,
        monotonic_ns=started_ns,
    )
    calls = hold(seconds)
    ended_ns = time.monotonic_ns()
    emit_event(
        STALL_FAULT_EVENT,
        severity=logging.WARNING,
        component="inference",
        operation="stall_fault",
        outcome="ended",
        stalled_in=held_in,
        duration_ms=(ended_ns - started_ns) / 1e6,
        count=calls,
        monotonic_ns=ended_ns,
    )
    return {
        "kind": kind,
        "function": held_in,
        "pid": os.getpid(),
        # The loop runs on the main thread, whose OS thread id is the pid.
        "os_thread_id": threading.get_native_id(),
        "hold_start_monotonic_ns": started_ns,
        "hold_end_monotonic_ns": ended_ns,
        "calls": calls,
    }
