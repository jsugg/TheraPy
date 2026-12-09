"""A refused explicit start leaves the previous draft's cancellation intact."""

from os import getenv

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play, wait_for_phase
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _hold_the_rebuild,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = [
    pytest.mark.dom,
    WORKLET_ONLY,
    pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger"),
]


def _start_tap(page: Page) -> bool:
    return page.evaluate("""() => {
        const start = new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}, cancelable: true});
        document.dispatchEvent(start);
        return start.detail.admission;
    }""")


@pytest.mark.parametrize("reject_competitor", [False, True], ids=["cancel-after-replay", "reject-then-cancel"])
def test_old_draft_cancel_preserves_replayed_hold(app: AppHarness, reject_competitor: bool) -> None:
    simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    page = app.page
    page.wait_for_function("() => captureGraph?.kind === 'worklet' && captureSource")
    assert _start_tap(page) is True
    first = page.evaluate("() => externalNativeId")
    assert first
    wait_for_phase(app, "begin")
    play(app, 8_000, 0)
    page.wait_for_function("""id => nativeRows.get(id)?.sounded
        && window.__rampMic.indexNow() >= 8_800""", arg=first)

    _hold_the_rebuild(app)
    mic = page.locator("#mic")
    unsent = page.locator("[data-voice-unsent]")
    expect(unsent).to_have_count(1)
    mic.hover()
    page.mouse.down()
    page.wait_for_function("() => pendingLedgerPress?.mode === 'hold' && pendingLedgerPress.dockId")
    page.evaluate("() => __releaseCaptureRebuild()")
    page.wait_for_function("() => captureGraph?.ledger && !pendingLedgerPress && !rebuildDock && nativeGesture")

    snapshot = """() => ({
        failed: failedExternalNative?.id ?? null,
        physical: nativeGesture,
        contact: VoiceDock.openContact(),
        drafts: captureRecoveryStore.items().filter(({record}) => record.effect.type === "draft")
          .map(({record}) => record.effect.id),
    })"""
    before = page.evaluate(snapshot)
    assert before["failed"] == first and before["drafts"] == [first]  # noqa: PT018
    assert before["physical"] != first and before["contact"]  # noqa: PT018
    if reject_competitor:
        assert _start_tap(page) is False
    after_start = page.evaluate(snapshot)
    page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {
        detail: {cancelled: true},
    }))""")
    after_cancel = page.evaluate(snapshot)

    assert after_cancel == {**before, "failed": None, "drafts": []}, (before, after_start, after_cancel)
    assert after_start == before
    expect(unsent).to_have_count(0)
    expect(mic).to_have_attribute("aria-pressed", "true")
    page.mouse.up()
