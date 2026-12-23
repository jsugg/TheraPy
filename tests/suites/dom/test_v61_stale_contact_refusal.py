import pytest

from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness
from tests.suites.dom.ramp_microphone import (
    play,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.v61_recorder_storage import clock_taps, storage_lock
from tests.suites.dom.v61_recorder_witness import LATER, _open, _release, _wait_for_tag

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("v61_shell")]


@pytest.mark.parametrize("kind", CAPTURE_KINDS)
def test_old_storage_refusal_cannot_steal_a_real_hold_release(app: AppHarness, kind: str) -> None:
    p, q = storage_lock(app, kind)
    clock_taps(p)
    p.mouse.down()
    p.mouse.up()
    p.wait_for_timeout(75)
    p.mouse.down()
    p.mouse.up()
    p.wait_for_timeout(85)
    p.mouse.down()
    p.wait_for_function(
        "() => edges.filter(e=>e[0]==='therapy:voice-start').length===2"
    )
    q.evaluate("locking=false")
    wait_for_phase(app, "begin")
    play(app, 3200, 10000)
    p.mouse.up()
    p.wait_for_timeout(1000)
    (turn_id,) = wire_turn_order(app)
    assert not p.evaluate("captureActive"), (
        "the new hold kept recording after real pointerup"
    )
    assert any(
        -13_200 <= sample < -10_000 for sample in wire_turns(app).get(turn_id, [])
    ), "the new hold's audio never went out"
    assert any(
        m.get("phase") == "end" and m.get("turn_id") == turn_id
        for m in app.sent_on_every_peer()
    ), "the new hold never sent its end"
    q.close()


def test_late_refusal_does_not_eat_the_next_hold_release(app: AppHarness) -> None:
    """Letting go of the second hold must send its message even if the first tap was refused late."""
    _open(app)
    app.page.evaluate(
        """() => {
            audioTurnOutboxHydrationState = "pending";
            audioTurnOutboxHydration = new Promise(resolve => { window.__hydrate = resolve; });
            window.__tap(1);
            window.__tap(2);
            window.__press("pointerdown", 3);
        }""",
    )
    app.page.wait_for_function("() => window.__starts.length === 2")
    app.page.evaluate(
        """async tag => {
            audioTurnOutboxHydrationState = "ready";
            window.__hydrate(true);
            const [first, next] = await Promise.all(window.__starts.map(event => event.admission));
            if (first || !next) throw new Error("expected old refusal and new admission");
            window.__tag(tag);
        }""",
        LATER,
    )
    wait_for_phase(app, "begin")
    _wait_for_tag(app, LATER)
    _release(app, 3)

    app.page.wait_for_timeout(1000)
    (turn_id,) = wire_turn_order(app)
    assert LATER in wire_turns(app).get(turn_id, []), (
        "letting go of the second hold never sent its audio after the first tap was refused"
    )
    assert any(
        message.get("phase") == "end" and message.get("turn_id") == turn_id
        for message in app.sent_on_every_peer()
    ), "letting go of the second hold never closed its message"
