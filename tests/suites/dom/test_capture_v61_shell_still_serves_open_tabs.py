"""A tab opened before the v62 cutover keeps running the v61 client against today's server until it
reloads. Served through the harness's v61 shell switch: a press sends its turn whole and the
server's answer settles it, and every v61 worker file the tab fetches is served and precached."""

from __future__ import annotations

import re
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    assert_whole_ramp,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_mstp_capture_backend import STATIC

pytestmark = pytest.mark.dom


@pytest.fixture
def v61_app(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> AppHarness:
    monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    app = cast("AppHarness", request.getfixturevalue("app"))
    app.page.add_init_script(RAMP_MICROPHONE)
    return app


def _shell() -> set[str]:
    service_worker = (STATIC / "sw.js").read_text(encoding="utf-8")
    match = re.search(r"const SHELL = \[(.*?)\];", service_worker, re.S)
    assert match is not None
    return set(re.findall(r'"(/[^"]*)"', match.group(1)))


# Needs the track processor: asserts the tab fetches the v61 track-processor worker, which a worklet page never loads.
@pytest.mark.mstp
def test_an_open_v61_tab_sends_a_turn_and_its_answer_settles_it(
    v61_app: AppHarness,
) -> None:
    app = v61_app
    fetched: list[str] = []
    app.page.on("request", lambda request: fetched.append(request.url))
    app.reopen()
    assert app.page.evaluate("() => typeof window.CaptureV62 === 'undefined'"), (
        "not the v61 page"
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => captureSource !== null", timeout=8_000)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true}))"""
    )
    wait_for_phase(app, "begin")
    app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 8_000 + 1_600", timeout=8_000
    )
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true}))"""
    )
    wait_for_phase(app, "end")
    ((turn_id, turn),) = wire_turns(app).items()
    assert_whole_ramp(turn, 0, 8_000)
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "accepted",
            "acceptance": "durable_audio",
            "session_id": "test-session",
        },
    )
    app.page.wait_for_function(
        "() => document.querySelectorAll('[data-voice-transcribing]').length === 1",
        timeout=8_000,
    )

    paths = {re.sub(r"^https?://[^/]+", "", url).split("?", 1)[0] for url in fetched}
    v61_workers = sorted(path for path in paths if path.startswith("/capture-v61/"))
    assert "/capture-v61/mic-capture-worker.js" in v61_workers, sorted(paths)
    lazy = {
        *v61_workers,
        "/app.js",
        "/mic-capture-clock.js",
        "/ui/voice-dock.js",
    } & paths
    missing = sorted(lazy - _shell())
    assert not missing, (
        f"the open v61 tab fetches files the service worker does not keep: {missing}"
    )
