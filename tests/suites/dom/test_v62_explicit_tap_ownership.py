"""An explicit tap owns its reservation and any draft left by a graph fault."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import play, wait_for_phase
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _hold_the_rebuild,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_v62_cold_tap_ownership import (
    _defer_rebuild,  # pyright: ignore[reportPrivateUsage]
    _explicit_cancel,  # pyright: ignore[reportPrivateUsage]
    _explicit_start,  # pyright: ignore[reportPrivateUsage]
    _settle_rebuild,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(V61, reason="v62 capture ledger")]


def test_an_explicit_tap_can_cancel_its_draft_during_a_physical_hold(app: AppHarness) -> None:
    page = _prepare(app)
    page.wait_for_function("""() => captureGraph?.ledger && captureStandbyGraph
        && captureGraphPromise === null""")
    assert _explicit_start(page)
    turn_id = page.evaluate("() => externalNativeId")
    assert turn_id
    page.wait_for_function("() => captureSource && captureGraph?.ledger.renderNode")
    page.evaluate("() => captureGraph.ledger.renderNode.port.postMessage('test:open-input')")
    wait_for_phase(app, "begin")
    play(app, 8_000, 0)
    page.wait_for_function("""id => nativeRows.get(id)?.sounded
        && window.__rampMic.indexNow() >= 8_800""", arg=turn_id)

    _hold_the_rebuild(app)
    expect(page.locator("[data-voice-unsent]")).to_have_count(1)
    mic = page.locator("#mic")
    mic.hover()
    page.mouse.down()
    expect(mic).to_have_attribute("aria-pressed", "true")
    contact = page.wait_for_function(
        "() => pendingLedgerPress?.mode === 'hold' && pendingLedgerPress.dockId"
    ).json_value()
    assert page.evaluate("() => failedExternalNative?.id") == turn_id

    _explicit_cancel(page)

    assert page.evaluate("() => failedExternalNative?.id ?? null") is None
    expect(page.locator("[data-voice-unsent]")).to_have_count(0)
    assert page.evaluate("() => pendingLedgerPress?.dockId") == contact
    expect(mic).to_have_attribute("aria-pressed", "true")
    page.mouse.up()
    page.evaluate("() => __releaseCaptureRebuild()")
    expect(mic).to_have_attribute("aria-pressed", "false")


@pytest.mark.parametrize("phase", ["active", "rebuilding", "replayed"])
def test_a_second_explicit_start_cannot_share_a_cold_tap(app: AppHarness, phase: str) -> None:
    page = _prepare(app)
    if phase != "active":
        _defer_rebuild(page)
    assert _explicit_start(page)
    if phase == "replayed":
        _settle_rebuild(page)
        page.wait_for_function("() => !rebuildDock && !pendingLedgerPress")
    reservation = "() => ({id: externalNativeId, pending: pendingLedgerPress?.mode ?? null})"
    before = page.evaluate(reservation)
    assert before["id"] or before["pending"] == "tap"

    assert _explicit_start(page) is False

    assert page.evaluate(reservation) == before
    _explicit_cancel(page)
    if phase == "rebuilding":
        _settle_rebuild(page)
    assert page.evaluate("""() => !externalNativeId && !pendingLedgerPress
        && !captureGraph.ledger.waitingForMicrophone && nativeRows.size === 0""")
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")
    assert all(message["type"] != "audio_turn" for message in app.sent())
