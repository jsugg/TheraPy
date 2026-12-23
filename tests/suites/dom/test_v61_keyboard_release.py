import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness
from tests.suites.dom.ramp_microphone import (
    play,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.v61_recorder_input import aim, connect_from_text, setup
from tests.suites.dom.v61_recorder_witness import LATER, _open, _wait_for_tag

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("v61_shell")]


def _wait_until_recorded(app: AppHarness) -> None:
    """The recorder hands over the words in batches, the last one after they end."""
    app.page.wait_for_function(
        "() => capturedChunks.some((chunk) => chunk.some((sample) => sample <= -9_800))", timeout=3_000
    )


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_tab_during_enter_hold_keeps_the_spoken_part(app: AppHarness, kind: str) -> None:
    p = setup(app, kind)
    p.reload()
    connect_from_text(app, kind)
    p.locator("#mic").focus()
    p.keyboard.down("Enter")
    wait_for_phase(app, "begin")
    play(app, 1600, 8300)
    _wait_until_recorded(app)
    p.keyboard.press("Tab")
    dest = p.evaluate("document.activeElement.id")
    p.keyboard.up("Enter")
    p.wait_for_timeout(350)
    assert dest != "mic"
    assert not p.evaluate("captureActive"), (
        "Talk kept recording after focus moved and Enter was released"
    )
    drafts = p.evaluate(
        """() => Array.from(unsentAudioTurnDrafts.values(), ({record}) => Array.from(record.pcm))"""
    )
    if drafts:
        assert len(drafts) == 1
        pcm = drafts[0]
    else:
        (turn_id,) = wire_turn_order(app)
        assert any(
            m.get("phase") == "end" and m.get("turn_id") == turn_id
            for m in app.sent_on_every_peer()
        )
        pcm = wire_turns(app)[turn_id]
    assert any(-9900 <= sample < -8300 for sample in pcm), (
        "the recorded words were lost"
    )


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
@pytest.mark.parametrize("promoted", [False, True], ids=["pending", "promoted"])
def test_tab_during_enter_preserves_a_latched_tap(
    app: AppHarness, kind: str, promoted: bool
) -> None:
    p = setup(app, kind)
    p.reload()
    connect_from_text(app, kind)
    aim(p)
    p.mouse.down()
    p.mouse.up()
    wait_for_phase(app, "begin")
    play(app, 1600, 8300)
    _wait_until_recorded(app)

    mic = p.locator("#mic")
    mic.focus()
    mic.evaluate("""mic => {
        mic.addEventListener("keydown", event => {
            window.enterDownAt = event.timeStamp;
        }, {once: true});
        mic.addEventListener("blur", event => {
            window.enterHeldMs = event.timeStamp - window.enterDownAt;
        }, {once: true});
    }""")
    p.keyboard.down("Enter")
    if promoted:
        p.wait_for_timeout(300)
    p.keyboard.press("Tab")
    p.keyboard.up("Enter")

    assert (p.evaluate("window.enterHeldMs") >= 200) == promoted
    p.wait_for_function("!captureActive")
    expect(p.locator("[data-voice-unsent]")).to_be_visible(timeout=2000)
    drafts = p.evaluate(
        "() => Array.from(unsentAudioTurnDrafts.values(), ({record}) => Array.from(record.pcm))"
    )
    assert len(drafts) == 1
    assert any(-9900 <= sample < -8300 for sample in drafts[0]), (
        "the draft lost the words recorded before Enter"
    )
    assert len(wire_turn_order(app)) == 1
    expect(mic).to_have_attribute("aria-pressed", "false")


def test_enter_released_after_mic_focus_moves_keeps_a_draft(app: AppHarness) -> None:
    """Moving keyboard focus off Talk during an Enter hold must leave the spoken part as a draft."""
    _open(app)
    app.page.evaluate("tag => window.__tag(tag)", LATER)
    app.page.locator("#mic").focus()
    app.page.keyboard.down("Enter")
    wait_for_phase(app, "begin")
    _wait_for_tag(app, LATER)
    other = app.page.locator("#text-toggle")
    other.focus()
    expect(other).to_be_focused()
    app.page.keyboard.up("Enter")

    expect(app.page.locator("[data-voice-unsent]")).to_be_visible(timeout=1500)
