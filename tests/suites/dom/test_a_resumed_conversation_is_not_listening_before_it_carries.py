"""A resumed conversation says it is listening only once its channel carries.

Every connect starts the transcript over, so the offer answer of a reconnect to
the same conversation renders it as "resumed" — and that render set the status to
listening while the new peer had no ICE and no open channel. Anything the owner
said then could not be carried (real-e2e: `.e2e-tmp/sweep-fbbd72a.log:634`, the
network-flap measurement marked `listening` 0.4 ms after the answer, 66 ms before
ICE and 160 ms before the channel opened). Listening is a promise about the
channel, not the peer.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_background_resume import DETAIL, SESSION, TURNS

pytestmark = pytest.mark.dom


def test_a_resumed_connect_is_not_listening_before_its_channel_carries(
    app: AppHarness,
) -> None:
    """Observation window: from the resumed offer answer until the channel opens
    and the server says it is ready; then the status must be listening."""
    app.api["/api/resumable"] = {"session_id": SESSION}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": SESSION,
        "resumed": True,
        "turns": [
            {key: turn[key] for key in ("role", "text", "language", "modality")}
            for turn in TURNS
        ],
    }
    app.reopen()
    app.start_conversation()

    before = app.page.evaluate(
        """() => ({
          state: document.getElementById('status').dataset.state,
          channel: window.__rtc.channel()?.readyState ?? null,
        })"""
    )
    assert before["channel"] != "open", f"the channel opened too early: {before}"
    assert before["state"] != "listening", (
        f"a resumed conversation claimed to be listening before it could carry: {before}"
    )

    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function(
        "() => document.getElementById('status').dataset.state === 'listening'",
        timeout=8000,
    )
