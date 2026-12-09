"""A conversation that ends is closed by its worker, on main's timer (C2 §6.3, S7g).

Finalization was a worker's own affair: a grace on its own clock, which a resume
landing in another worker could not reach. A real browser holds one conversation on a
real server with real worker processes, and leaves. Main arms and starts; the worker
that held the conversation closes the session; the row says so.

Test mode, for its scripted model: a real model takes the lane more than five minutes over
the four generations of a closing, and none of that is what is under test here.

**Observation window (G-17).** From the cursor opening before the conversation's first
turn to its `voice.session_closed`.

RED before S7g: no `voice.session_closing` is ever emitted. Mutations: the worker
closes on its own clock -> main arms nothing -> RED; main finalizes it itself -> the
closing names main -> RED.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Final, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.voice_helpers import process_identities
from tests.utils.server_events import ServerEventCursor

pytestmark = pytest.mark.e2e

_CLOSING_EVENT: Final = "voice.session_closing"
_CONNECT_BUDGET_MS: Final = 8_000
#: The reconnect grace (5 s), and a scripted model's four answers.
_CLOSED_BUDGET_S: Final = 30.0
_REQUEST_TIMEOUT_S: Final = 10.0


def _stored_session(server: str, session: str) -> dict[str, object]:
    url = f"{server}/api/sessions/{session}"
    with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_S) as response:  # noqa: S310
        stored = cast("dict[str, object]", json.loads(response.read()))
    return cast("dict[str, object]", stored["session"])


def _latest_session(server: str) -> str:
    url = f"{server}/api/sessions"
    with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_S) as response:  # noqa: S310
        listed = cast("dict[str, object]", json.loads(response.read()))
    sessions = cast("list[dict[str, object]]", listed["sessions"])
    return cast(str, sessions[0]["id"])


def test_a_conversation_that_ends_is_closed_by_its_worker_on_mains_timer(
    webrtc_page: Page,
    full_user_journey_server: str,
    full_user_journey_data_dir: Path,
) -> None:
    page, server = webrtc_page, full_user_journey_server
    log = full_user_journey_data_dir / "server.log"
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_BUDGET_MS
    )

    with ServerEventCursor(log) as cursor:
        page.locator("#text-toggle").click()
        page.locator("#text").fill("I want to think about a demanding day.")
        page.locator("#text").press("Enter")
        cursor.wait_for_fields(
            {"event.name": "voice.reply_archived"}, timeout=_CLOSED_BUDGET_S
        )
        session = _latest_session(server)
        # The page goes, and the conversation with it.
        page.goto("about:blank")
        armed = cursor.wait_for_fields(
            {"event.name": _CLOSING_EVENT, "outcome": "armed", "session_id": session},
            timeout=_CLOSED_BUDGET_S,
        ).record
        started = cursor.wait_for_fields(
            {"event.name": _CLOSING_EVENT, "outcome": "started", "session_id": session},
            timeout=_CLOSED_BUDGET_S,
        ).record
        closed = cursor.wait_for_fields(
            {"event.name": "voice.session_closed", "session_id": session},
            timeout=_CLOSED_BUDGET_S,
        ).record

    processes = process_identities(log)
    deciding: dict[str, object] = {
        "main": processes.main,
        "workers": sorted(processes.workers),
        "armed_by": armed.get("service.instance.id"),
        "started_by": started.get("service.instance.id"),
        "closed_by": closed.get("service.instance.id"),
    }
    print("[closing] " + json.dumps(deciding, sort_keys=True), flush=True)
    assert armed.get("service.instance.id") == processes.main, deciding
    assert started.get("service.instance.id") == processes.main, deciding
    assert closed.get("service.instance.id") in processes.workers, deciding
    stored = _stored_session(server, session)
    print(f"[closing] ended_at={stored.get('ended_at')}", flush=True)
    assert stored.get("ended_at") is not None
