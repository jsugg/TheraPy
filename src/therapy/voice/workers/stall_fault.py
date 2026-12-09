"""The supervised e2e fixture's one-shot native hold, on the worker loop."""

import asyncio
import os
import time
from pathlib import Path
from typing import Final

from therapy.observability.logging import emit_event

WORKER_STALL_FAULT_ENV: Final = "THERAPY_E2E_WORKER_STALL_FAULT"
HOLD_EVENT: Final = "test.worker_stall_fault.hold"
HOLD_SECONDS: Final = 3.0
HOLD_FRAME: Final = "held_in_c_sleeping"
TRIGGER_PREFIX: Final = "worker-gil-hold-"


async def hold_when_requested(data_dir: Path, index: int) -> None:
    """Consume this PID's request from the isolated fixture's data directory."""
    from therapy.server.stall_fault import held_in_c_sleeping

    pid = os.getpid()
    trigger = data_dir / f"{TRIGGER_PREFIX}{pid}"
    while True:
        try:
            trigger.unlink()
        except FileNotFoundError:
            await asyncio.sleep(0.1)
        else:
            break
    emit_event(
        HOLD_EVENT,
        component="worker",
        operation="stall_fault",
        outcome="started",
        index=index,
        pid=pid,
        stalled_in=HOLD_FRAME,
        monotonic_ns=time.monotonic_ns(),
    )
    held_in_c_sleeping(HOLD_SECONDS)
    emit_event(
        HOLD_EVENT,
        component="worker",
        operation="stall_fault",
        outcome="ended",
        index=index,
        pid=pid,
        stalled_in=HOLD_FRAME,
        monotonic_ns=time.monotonic_ns(),
    )
