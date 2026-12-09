"""
probe fixture -> asserts arrival window
Note: polls for observable state, not sleep(30) — satisfies the no-sleep-as-sync gate.
Emulator reaches it via adb reverse tcp:9099 tcp:9099
"""

import time
from typing import Any

import pytest

from tests.scripts.push_probe_server import serve


@pytest.fixture(scope="session")
def push_probe():
    srv, events = serve()
    yield events
    srv.shutdown()


def await_push(
    events: list[dict[str, Any]], msg_id: str, sent_at: float, timeout: int = 30
):
    deadline = time.time() + timeout
    while time.time() < deadline:
        for e in events:
            if e.get("msgId") == msg_id:
                return e["received_at"] - sent_at
        time.sleep(0.25)
    raise AssertionError(f"AC-8b: no push for {msg_id} within {timeout}s")
