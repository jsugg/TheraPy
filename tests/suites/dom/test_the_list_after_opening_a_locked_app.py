"""Opened while locked, the app shows the conversations once the PIN is given.

On a laptop the list stays on screen. It was asked for once, behind the lock screen, and went on
saying "Request failed (423)" after the unlock, with none of the person's conversations in it.
"""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_an_app_lock_is_not_an_outage import (
    _server_lock,  # pyright: ignore[reportPrivateUsage]
    _unlock_with_pin,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

ROW: dict[str, object] = {
    "id": "earlier", "title": "A long walk by the sea", "started_at": "2026-12-22T18:00:00+00:00",
    "ended_at": "2026-12-22T18:20:00+00:00", "summary": None, "language": "en", "turn_count": 4,
    "voice_intake_count": 0, "preview": "It helped to be outside.", "pinned": False,
}

#: Everything the list ever says, so that a text shown for a moment counts too.
_LISTEN = """() => {
  window.__said = [];
  const watch = () => {
    const list = document.querySelector("#session-list");
    if (!list) return;
    const note = () => { if (list.textContent.trim()) window.__said.push(list.textContent); };
    note();
    new MutationObserver(note).observe(list, {childList: true, subtree: true, characterData: true});
  };
  document.addEventListener("DOMContentLoaded", watch);
}"""
_RAW_ERROR = re.compile(r"request failed|\b[45]\d\d\b", re.IGNORECASE)


@pytest.mark.parametrize("width", [1366, 390])
def test_the_conversations_are_there_after_the_unlock(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 633})
    app.api["/api/sessions"] = {"sessions": [ROW]}
    app.api["/api/auth/unlock/pin"] = {}
    _server_lock(app, locked=True)
    app.break_endpoint("/api/sessions", 423)
    app.page.add_init_script(f"({_LISTEN})()")
    app.reopen()
    app.page.add_script_tag(url="/ui/account-gate.js")
    app.page.wait_for_selector("#therapy-lock", state="attached", timeout=8000)

    app.repair_endpoint("/api/sessions")
    _unlock_with_pin(app)

    listed = app.page.locator("#session-list")
    if width == 390:
        app.page.evaluate("() => window.Sessions.open()")
    expect(listed).to_contain_text("A long walk by the sea", timeout=4000)
    said = app.page.evaluate("() => window.__said")
    assert not [text for text in said if _RAW_ERROR.search(text)], said


def test_a_list_that_loaded_is_not_asked_for_again_by_an_unlock(app: AppHarness) -> None:
    app.page.set_viewport_size({"width": 1366, "height": 633})
    app.api["/api/sessions"] = {"sessions": [ROW]}
    _server_lock(app, locked=False)
    app.reopen()
    expect(app.page.locator("#session-list")).to_contain_text("A long walk by the sea")
    asked: list[str] = []
    app.page.on("request", lambda request: asked.append(request.url) if request.url.endswith("/api/sessions") else None)

    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    app.page.wait_for_timeout(500)

    assert asked == []
