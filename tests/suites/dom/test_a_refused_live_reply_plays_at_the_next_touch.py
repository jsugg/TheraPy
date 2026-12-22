"""An iPhone refuses to start sound outside a touch unless the microphone is on. The app asked once, as
the call connected, so a refusal then left every spoken reply silent until its play button was tapped.
"""

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

_REFUSE_WITHOUT_A_TOUCH = """() => {
  const player = document.getElementById('bot-audio');
  window.__playing = false;
  window.__allowed = false;
  Object.defineProperty(player, 'paused', {configurable: true, get: () => !window.__playing});
  player.play = () => {
    if (!window.__allowed) return Promise.reject(new DOMException('refused', 'NotAllowedError'));
    window.__playing = true;
    return Promise.resolve();
  };
  addEventListener('pointerup', () => { window.__allowed = true; }, true);
  const connection = window.__rtc.latest();
  const stream = new AudioContext().createMediaStreamDestination().stream;
  connection.ontrack({track: stream.getAudioTracks()[0], streams: [stream]});
}"""


def _connected(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def test_a_refused_player_starts_at_the_next_touch(app: AppHarness) -> None:
    _connected(app)
    app.page.evaluate(_REFUSE_WITHOUT_A_TOUCH)
    app.page.wait_for_timeout(200)
    assert app.page.evaluate("window.__playing") is False
    app.page.mouse.click(5, 300)
    app.page.wait_for_function("window.__playing", timeout=2_000)


def test_a_player_already_playing_is_left_alone(app: AppHarness) -> None:
    _connected(app)
    app.page.evaluate(_REFUSE_WITHOUT_A_TOUCH)
    app.page.mouse.click(5, 300)
    app.page.wait_for_function("window.__playing", timeout=2_000)
    app.page.evaluate("""() => { window.__asked = 0; const player = document.getElementById('bot-audio');
      const play = player.play; player.play = () => { window.__asked += 1; return play(); }; }""")
    app.page.mouse.click(5, 300)
    app.page.wait_for_timeout(200)
    assert app.page.evaluate("window.__asked") == 0
