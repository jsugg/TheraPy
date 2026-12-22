import pytest

from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness
from tests.suites.dom.ramp_microphone import play, wait_for_phase, wire_turns
from tests.suites.dom.v61_recorder_storage import clock_taps, storage_lock
from tests.suites.dom.v61_recorder_witness import (
    EARLIER,
    LATER,
    _complete_tap_without_earlier_pcm,
    _open,
    _wait_for_tag,
)

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("v61_shell")]


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_released_press_during_real_storage_read_cannot_seed_the_next_message(
    app: AppHarness, kind: str
) -> None:
    p, q = storage_lock(app, kind)
    clock_taps(p)
    p.mouse.down()
    play(app, 3200, 3000)
    p.wait_for_function("() => pendingVoiceAdmission !== null")
    p.mouse.up()
    q.evaluate("locking=false")
    p.wait_for_function("() => audioTurnOutboxHydrationState==='ready'")
    p.mouse.down()
    p.mouse.up()
    wait_for_phase(app, "begin")
    play(app, 2400, 12000)
    p.mouse.down()
    p.mouse.up()
    wait_for_phase(app, "end")
    pcm = next(iter(wire_turns(app).values()))
    old = sum(-6200 <= v < -3000 for v in pcm)
    new = sum(-14400 <= v < -12000 for v in pcm)
    assert new, "the successor must carry its own sound"
    assert not old, f"the successor sent {old} samples from the released press"
    q.close()


def test_release_while_hydration_waits_keeps_earlier_audio_out_of_the_next_message(
    app: AppHarness,
) -> None:
    """The owner's next message must never include sound from a press they already released."""
    _open(app)
    app.page.evaluate(
        """tag => {
            audioTurnOutboxHydrationState = "pending";
            audioTurnOutboxHydration = new Promise(resolve => { window.__hydrate = resolve; });
            window.__tag(tag);
            window.__press("pointerdown", 1);
        }""",
        EARLIER,
    )
    _wait_for_tag(app, EARLIER)
    app.page.wait_for_function("() => window.__starts.length === 1")
    app.page.evaluate(
        """async tag => {
            window.__press("pointerup", 1);
            audioTurnOutboxHydrationState = "ready";
            window.__hydrate(true);
            if (await window.__starts[0].admission) throw new Error("released press was admitted");
            window.__tag(tag);
            window.__tap(2);
        }""",
        LATER,
    )
    _complete_tap_without_earlier_pcm(app, 3)
