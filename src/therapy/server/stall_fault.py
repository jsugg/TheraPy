"""Test-only fault: freeze the event loop with the GIL held in native code.

AC-15 requires every diagnostic instrument to be shown firing on a synthetic
instance of the failure it targets. The out-of-process stall dump targets a
loop frozen by native code that holds the GIL, which no in-process watcher can
see; this is that failure, produced on demand from a named frame on the loop
thread, in two shapes the real ones take:

* `held_in_c_sleeping` — a C call that blocks without releasing the GIL
  (`ctypes.PyDLL` keeps it across the call, unlike `CDLL`);
* `held_in_c_on_cpu` — C code computing with the GIL held, the shape of an
  espeak or ONNX initialisation: the builtin `sum` drains a C iterator without
  ever reaching the eval loop's GIL-drop check;
* `held_in_python` — pure-Python CPU work on the loop. It hands the GIL to
  other threads every switch interval, so in-process watchers can see it; it
  is here for the out-of-process reader instead, whose non-pausing read races a
  thread that is running bytecode and must fall back to a pausing one.

The route exists only when `THERAPY_E2E_STALL_FAULT=1`; otherwise `install`
registers nothing, so no shipped server can be asked to freeze itself. The
serving lifespan installs it, never an import, which conversation workers also
perform, and `uninstall` takes it down at shutdown. Each
hold logs witnesses on `CLOCK_MONOTONIC` — the clock the supervisor's dump
events use — so "no dump" can never be confused with "no hold".

The inference service runs a loop of its own, so the same switch adds three more
routes: one forwards a hold to that service's loop
(`therapy.inference.stall_fault`, which reuses the native holds here), one asks
it `hello`, whose pid tells a replaced service from the one that was held, and
one has it hold one conversation's next live reply batch until that batch's
cancel arrives, then return it a set time later.
Each opens a connection of its own, so test traffic never shares the request
client's.
"""

from __future__ import annotations

import asyncio
import ctypes
import functools
import itertools
import logging
import math
import os
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from typing import Final, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from therapy.inference.fault_switch import STALL_FAULT_ENV
from therapy.inference.protocol import (
    MAX_ID_CHARS,
    MAX_STALL_FAULT_S,
    ProtocolError,
    StallFaultKind,
    read_frame,
    write_frame,
)
from therapy.observability.logging import emit_event
from therapy.server.fault_routes import ahead_of_the_app, withdraw

STALL_FAULT_PATH: Final = "/api/testing/stall-fault"
INFERENCE_STALL_FAULT_PATH: Final = "/api/testing/inference-stall-fault"
INFERENCE_HELLO_PATH: Final = "/api/testing/inference-hello"
INFERENCE_SYNTHESIS_STALL_PATH: Final = "/api/testing/inference-synthesis-stall"
HOLD_EVENT: Final = "test.stall_fault.hold"

#: How long past the hold the service's answer may take to arrive.
_ANSWER_SLACK_S: Final = 30.0
_HELLO_TIMEOUT_S: Final = 10.0

#: Calibration rounds and the items each sums: ~5 ms a round (~25 ms in all).
#: A descheduled round reads slow; the fastest round still reads the true rate.
_CALIBRATION_ROUNDS: Final = 5
_CALIBRATION_ITEMS: Final = 1_000_000

#: Headroom on the calibrated on-CPU hold, so one call outlasts the request.
_ON_CPU_MARGIN: Final = 2.0

type Arm = Literal["sleeping", "on_cpu", "python"]


class StallFaultRequest(BaseModel):
    """Which native hold to perform, and for how long."""

    arm: Arm
    seconds: float = Field(gt=0, le=30)


def held_in_c_sleeping(seconds: float) -> int:
    """Block in C for `seconds` with the GIL held; return the native calls made."""
    ctypes.PyDLL(None).usleep(int(seconds * 1_000_000))
    return 1


def items_per_second() -> float:
    """The fastest round's rate: descheduling only ever slows a round down."""
    fastest = math.inf
    for _ in range(_CALIBRATION_ROUNDS):
        started = time.perf_counter()
        sum(itertools.repeat(1, _CALIBRATION_ITEMS))
        fastest = min(fastest, time.perf_counter() - started)
    return _CALIBRATION_ITEMS / max(fastest, 1e-9)


def held_in_c_on_cpu(seconds: float, rate: float | None = None) -> int:
    """Compute in C for at least `seconds` with the GIL held; return the calls made.

    `rate` is the calibrated items per second; without it the hold calibrates
    itself first, and the bytecode between its timed rounds can drop the GIL.
    """
    if rate is None:
        rate = items_per_second()
    deadline = time.monotonic() + seconds
    calls = 0
    while (remaining := deadline - time.monotonic()) > 0:
        # Normally one call, since the margin outlasts the deadline. A second
        # runs only if the call ran slower than the calibrated rate, and the
        # bytecode between calls can drop the GIL.
        sum(itertools.repeat(1, math.ceil(remaining * rate * _ON_CPU_MARGIN)))
        calls += 1
    return calls


def held_in_python(seconds: float) -> None:
    """Run Python bytecode on the calling thread for `seconds`; no native call."""
    deadline = time.monotonic() + seconds
    spins = 0
    while time.monotonic() < deadline:
        spins += 1


#: Each arm returns how many native calls held the GIL, or `None` for bytecode.
_ARMS: Final[dict[Arm, Callable[[float], int | None]]] = {
    "sleeping": held_in_c_sleeping,
    "on_cpu": held_in_c_on_cpu,
    "python": held_in_python,
}


async def hold_the_loop(body: StallFaultRequest) -> dict[str, object]:
    """Hold the GIL on the loop thread itself; answer once it is released."""
    hold = _ARMS[body.arm]
    held_in = hold.__name__
    if hold is held_in_c_on_cpu:
        # Calibrated before the start witness: no timed round runs inside the hold.
        hold = functools.partial(held_in_c_on_cpu, rate=items_per_second())
    started_ns = time.monotonic_ns()
    emit_event(
        HOLD_EVENT,
        severity=logging.WARNING,
        component="server",
        operation="stall_fault",
        outcome="started",
        stalled_in=held_in,
        monotonic_ns=started_ns,
    )
    calls = hold(body.seconds)
    ended_ns = time.monotonic_ns()
    emit_event(
        HOLD_EVENT,
        severity=logging.WARNING,
        component="server",
        operation="stall_fault",
        outcome="ended",
        stalled_in=held_in,
        duration_ms=(ended_ns - started_ns) / 1e6,
        # `count` is an allowed event field; an unlisted `calls` would be dropped.
        count=calls,
        monotonic_ns=ended_ns,
    )
    return {
        "arm": body.arm,
        "function": held_in,
        "pid": os.getpid(),
        "hold_start_monotonic_ns": started_ns,
        "hold_end_monotonic_ns": ended_ns,
        "calls": calls,
    }


class InferenceStallFaultRequest(BaseModel):
    """Which native hold the inference service's loop performs, and how long."""

    kind: StallFaultKind
    seconds: float = Field(gt=0, le=MAX_STALL_FAULT_S)


async def _ask_inference(
    header: dict[str, object], timeout_s: float
) -> dict[str, object]:
    """One message to the inference service on a connection of its own; its answer.

    A service killed before it answers is `502 inference_lost`: the liveness
    lane holds the loop past the point where the server replaces it.
    """
    socket_path = os.environ.get("THERAPY_INFERENCE_SOCKET")
    if not socket_path:
        raise HTTPException(503, {"reason": "inference_not_configured"})
    try:
        reader, writer = await asyncio.open_unix_connection(socket_path)
    except OSError as exc:
        raise HTTPException(503, {"reason": "inference_unreachable"}) from exc
    try:
        async with asyncio.timeout(timeout_s):
            await write_frame(writer, header)
            frame = await read_frame(reader)
    except TimeoutError as exc:
        raise HTTPException(504, {"reason": "inference_timeout"}) from exc
    except (OSError, ProtocolError) as exc:
        raise HTTPException(502, {"reason": "inference_lost"}) from exc
    finally:
        writer.close()
        with suppress(OSError):
            await writer.wait_closed()
    return frame.header


async def hold_the_inference_loop(
    body: InferenceStallFaultRequest,
) -> dict[str, object]:
    """Hold the inference service's loop; answer with its witnesses once released."""
    answer = await _ask_inference(
        {
            "type": "stall_fault",
            "id": uuid.uuid4().hex,
            "kind": body.kind,
            "seconds": body.seconds,
        },
        timeout_s=body.seconds + _ANSWER_SLACK_S,
    )
    if answer.get("type") != "stall_fault_held":
        raise HTTPException(
            502, {"reason": "inference_refused", "kind": answer.get("kind")}
        )
    return {
        key: value
        for key, value in answer.items()
        if key not in ("type", "id", "payload_bytes")
    }


async def inference_hello() -> dict[str, object]:
    """The inference service's `hello`: its pid, warmth and model states."""
    answer = await _ask_inference({"type": "hello"}, timeout_s=_HELLO_TIMEOUT_S)
    return {key: answer[key] for key in ("pid", "warm", "models")}


class InferenceSynthesisStallRequest(BaseModel):
    """Whose next live reply batch the service holds, how long after its cancel,
    and, when given, how long after another conversation's request queued behind it."""

    session_id: str = Field(min_length=1, max_length=MAX_ID_CHARS)
    seconds: float = Field(gt=0, le=MAX_STALL_FAULT_S)
    queued_behind_s: float | None = Field(default=None, gt=0, le=MAX_STALL_FAULT_S)


async def stall_the_next_synthesis_batch(
    body: InferenceSynthesisStallRequest,
) -> dict[str, object]:
    """Arm the service's one-shot slow batch; answer once it is armed."""
    answer = await _ask_inference(
        {
            "type": "synthesis_stall",
            "id": uuid.uuid4().hex,
            "session_id": body.session_id,
            "seconds": body.seconds,
            **(
                {}
                if body.queued_behind_s is None
                else {"queued_behind_s": body.queued_behind_s}
            ),
        },
        timeout_s=_HELLO_TIMEOUT_S,
    )
    if answer.get("type") != "synthesis_stall_armed":
        raise HTTPException(
            502, {"reason": "inference_refused", "kind": answer.get("kind")}
        )
    return {"session_id": body.session_id, "seconds": body.seconds}


_PATHS: Final = frozenset(
    {
        STALL_FAULT_PATH,
        INFERENCE_STALL_FAULT_PATH,
        INFERENCE_HELLO_PATH,
        INFERENCE_SYNTHESIS_STALL_PATH,
    }
)


def install(app: FastAPI) -> bool:
    """Register the fault routes only when the e2e lane asked for them."""
    if os.environ.get(STALL_FAULT_ENV) != "1":
        return False
    with ahead_of_the_app(app):
        app.add_api_route(STALL_FAULT_PATH, hold_the_loop, methods=["POST"])
        app.add_api_route(
            INFERENCE_STALL_FAULT_PATH, hold_the_inference_loop, methods=["POST"]
        )
        app.add_api_route(INFERENCE_HELLO_PATH, inference_hello, methods=["GET"])
        app.add_api_route(
            INFERENCE_SYNTHESIS_STALL_PATH,
            stall_the_next_synthesis_batch,
            methods=["POST"],
        )
    return True


def uninstall(app: FastAPI) -> None:
    """Take the fault routes down: the server is stopping."""
    withdraw(app, _PATHS)
