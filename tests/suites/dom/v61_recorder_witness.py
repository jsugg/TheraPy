from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)

__all__ = [
    "_open",
    "_press",
    "_release",
    "_wait_for_tag",
    "_complete_tap_without_earlier_pcm",
]

EARLIER = -4096
LATER = -8192


def _open(app: AppHarness) -> None:
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    open_ramp_microphone(app)
    go_live(app, "worklet")
    app.page.evaluate(
        """async () => {
            await audioTurnOutboxHydration;
            stopMicLevel();
            window.__press = (type, id) => document.getElementById("mic").dispatchEvent(
              new PointerEvent(type, {
                pointerId: id, isPrimary: true, button: 0,
                buttons: type === "pointerdown" ? 1 : 0, bubbles: true,
              }),
            );
            window.__tap = id => {
              window.__press("pointerdown", id);
              window.__press("pointerup", id);
            };
            window.__tag = value => {
              if (window.__tagSource?.context !== captureContext) {
                const source = captureContext.createConstantSource();
                source.connect(captureNode);
                source.start();
                window.__tagSource = source;
              }
              window.__tagSource.offset.value = value / 32768;
            };
            window.__heard = new Set();
            captureNode.port.addEventListener("message", ({data}) => {
              if (!(data instanceof Int16Array)) return;
              for (const tag of [-4096, -8192]) {
                if (data.includes(tag)) window.__heard.add(tag);
              }
            });
            window.__starts = [];
            document.addEventListener("therapy:voice-start", event => {
              window.__starts.push(event.detail);
            });
        }""",
    )


def _press(app: AppHarness, pointer_id: int) -> None:
    app.page.evaluate('id => window.__press("pointerdown", id)', pointer_id)


def _release(app: AppHarness, pointer_id: int) -> None:
    app.page.evaluate('id => window.__press("pointerup", id)', pointer_id)


def _wait_for_tag(app: AppHarness, tag: int) -> None:
    app.page.wait_for_function("tag => window.__heard.has(tag)", arg=tag, timeout=5000)


def _complete_tap_without_earlier_pcm(app: AppHarness, pointer_id: int) -> None:
    wait_for_phase(app, "begin")
    _wait_for_tag(app, LATER)
    app.page.evaluate("id => window.__tap(id)", pointer_id)
    wait_for_phase(app, "end")
    (turn_id,) = wire_turn_order(app)
    pcm = wire_turns(app)[turn_id]
    assert LATER in pcm, "the next message must contain the input tagged for it"
    assert EARLIER not in pcm, (
        f"the next message sent {pcm.count(EARLIER)} samples from the abandoned press"
    )
