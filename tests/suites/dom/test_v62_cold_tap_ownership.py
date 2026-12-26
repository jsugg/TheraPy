"""Cold v62 tap ownership across input sources and graph rebuilds."""

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(V61, reason="v62 cold tap")]


def _defer_rebuild(page: Page) -> None:
    page.wait_for_function("() => captureGraph?.ledger && captureGraphPromise === null")
    page.evaluate("""() => {
        if (captureStandbyGraph) closeCaptureGraph(captureStandbyGraph);
        captureStandbyGraph = null;
        const create = createCaptureGraph;
        createCaptureGraph = generation => new Promise(resolve => {
            window.__settleRebuild = () => resolve(create(generation));
        });
        handleCaptureGraphFailure(captureGraph, "processor_error");
    }""")


def _settle_rebuild(page: Page) -> None:
    page.wait_for_function("() => window.__settleRebuild")
    page.evaluate("() => __settleRebuild()")
    page.wait_for_function("() => captureGraph?.ledger")


def _explicit_start(page: Page) -> bool:
    return page.evaluate("""() => {
        const event = new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}, cancelable: true});
        document.dispatchEvent(event);
        return event.detail.admission;
    }""")


def _explicit_cancel(page: Page) -> None:
    page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {
        detail: {cancelled: true},
    }))""")


def _snapshot(page: Page) -> dict[str, object]:
    return page.evaluate("""() => ({
        live: voiceCaptureWasLive,
        waiting: Boolean(captureGraph?.ledger?.waitingForMicrophone),
        pressed: document.getElementById("mic").ariaPressed,
        rows: nativeRows.size,
        external: externalNativeId,
    })""")


def _assert_empty(app: AppHarness) -> None:
    assert _snapshot(app.page) == {
        "live": False, "waiting": False, "pressed": "false", "rows": 0, "external": None,
    }
    assert not any(message["type"] == "audio_turn" for message in app.sent())


def test_physical_quick_tap_and_hold_during_a_cold_rebuild(app: AppHarness) -> None:
    page = _prepare(app)
    _defer_rebuild(page)
    # A quick < 200 ms tap cancels cleanly without latching or claiming a failed recording.
    page.locator("#mic").click()
    assert page.evaluate("() => captureGraph === null && pendingLedgerPress === null && !voiceCaptureWasLive")
    expect(page.locator('.toast.show[data-notice="hold-to-talk"]')).to_be_visible(timeout=2_000)

    # A real hold (>= 200 ms) queued during a cold rebuild and released before PCM still
    # reports that the microphone didn't start once the rebuild settles.
    box = page.locator("#mic").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    try:
        page.wait_for_function("""() => captureGraph === null && window.__settleRebuild
            && pendingLedgerPress?.mode === "hold" && pendingLedgerPress.dockId""")
        _settle_rebuild(page)
        page.wait_for_function("() => !rebuildDock && !pendingLedgerPress && captureGraph?.ledger?.waitingForMicrophone")
    finally:
        page.mouse.up()
    print("Physical hold after cold graph rebuild, before PCM", _snapshot(page))
    _assert_empty(app)
    expect(page.get_by_text("The microphone didn't start.", exact=False)).to_be_visible()


def test_a_start_that_times_out_after_the_release_is_told_above_the_mic(app: AppHarness) -> None:
    page = _prepare(app)
    assert _explicit_start(page)
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#microphone-notice-text")).to_have_text("The microphone isn’t sending audio.", timeout=8_000)
    expect(page.locator("#microphone-retry")).to_have_text("Say it again")
    expect(page.locator("[data-voice-capture-failed]")).to_have_count(0)
    page.wait_for_timeout(1_000)
    expect(page.locator("#microphone-retry")).to_be_visible()
    _assert_empty(app)


def test_cancelling_a_cold_explicit_tap_clears_rejected_physical_tap(app: AppHarness) -> None:
    page = _prepare(app)
    assert _explicit_start(page)
    before = _snapshot(page)
    page.locator("#mic").click()
    after_click = _snapshot(page)
    _explicit_cancel(page)
    print("Before physical tap", before, "after physical tap", after_click, "after cancel", _snapshot(page))
    _assert_empty(app)


@pytest.mark.parametrize("explicit_first", [False, True], ids=["physical-first", "explicit-first"])
@pytest.mark.parametrize("rebuild", [False, True], ids=["active-graph", "rebuilding"])
@pytest.mark.parametrize("cancel", [False, True], ids=["release", "cancel"])
def test_cold_tap_pair_keeps_only_the_admitted_contact(
    app: AppHarness, explicit_first: bool, rebuild: bool, cancel: bool,
) -> None:
    page = _prepare(app)
    if rebuild:
        _defer_rebuild(page)
    mic = page.locator("#mic")
    if explicit_first:
        assert _explicit_start(page)
        mic.click()
        assert mic.get_attribute("aria-pressed") == "false"
        if rebuild and not cancel:
            _settle_rebuild(page)
            page.wait_for_function("() => !rebuildDock && !pendingLedgerPress")
            assert _snapshot(page)["waiting"] is True
        if cancel:
            _explicit_cancel(page)
        else:
            page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {
                detail: {cancelled: false},
            }))""")
    else:
        # Issue the second start in the same task while the first contact is armed; then hold past
        # HOLD_MS before releasing (or cancel immediately when testing cancellation).
        admission = mic.evaluate("""async (mic, cancel) => {
            const physical = type => mic.dispatchEvent(new PointerEvent(type, {
                pointerId: 47, pointerType: "touch", button: 0, isPrimary: true,
                bubbles: true, cancelable: true,
            }));
            physical("pointerdown");
            const explicit = new CustomEvent("therapy:voice-start", {
                detail: {mode: "tap"}, cancelable: true,
            });
            document.dispatchEvent(explicit);
            if (!cancel) {
                await new Promise(resolve => setTimeout(resolve, 260));
            }
            return explicit.detail.admission;
        }""", cancel)
        assert admission is False
        if rebuild and not cancel:
            _settle_rebuild(page)
            page.wait_for_function("() => !rebuildDock && !pendingLedgerPress")
        mic.evaluate("""(mic, cancel) => mic.dispatchEvent(new PointerEvent(
            cancel ? "pointercancel" : "pointerup", {
                pointerId: 47, pointerType: "touch", button: 0, isPrimary: true,
                bubbles: true, cancelable: true,
            }))""", cancel)
    if rebuild:
        if page.evaluate("() => captureGraph === null"):
            _settle_rebuild(page)
        page.wait_for_function("() => !rebuildDock && !pendingLedgerPress")
    _assert_empty(app)
    if cancel:
        # The card waits out a normal start-up before it shows.
        page.wait_for_timeout(2_500)
        expect(page.get_by_text("The microphone didn't start.", exact=False)).to_be_hidden()
    else:
        expect(page.get_by_text("The microphone didn't start.", exact=False)).to_be_visible()


def test_explicit_tap_replayed_during_rebuild_can_be_cancelled(app: AppHarness) -> None:
    page = _prepare(app)
    _defer_rebuild(page)
    assert _explicit_start(page)
    _settle_rebuild(page)
    page.wait_for_function("() => !rebuildDock && !pendingLedgerPress")
    assert _snapshot(page)["waiting"] is True
    page.locator("#mic").click()
    _explicit_cancel(page)
    _assert_empty(app)
    expect(page.get_by_text("Starting microphone…", exact=True)).to_be_hidden()
