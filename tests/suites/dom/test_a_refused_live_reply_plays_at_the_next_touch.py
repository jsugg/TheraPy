"""An iPhone refuses to start sound outside a touch unless the microphone is on. The app asked once, as
the call connected, so a refusal then left every spoken reply silent until its play button was tapped.
"""

from contextlib import suppress

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_voice_message_tap_seek_scrub import (
    _audio_state,  # pyright: ignore[reportPrivateUsage]
    _bubble_turn,  # pyright: ignore[reportPrivateUsage]
    _live_conversation,  # pyright: ignore[reportPrivateUsage]
    _make_wav,  # pyright: ignore[reportPrivateUsage]
    _serve_ranged,  # pyright: ignore[reportPrivateUsage]
    _tap_wave,  # pyright: ignore[reportPrivateUsage]
    _wait_layout_settled,  # pyright: ignore[reportPrivateUsage]
)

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


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
@pytest.mark.parametrize("touched", ["play", "waveform", "play-then-elsewhere"])
def test_a_touch_that_plays_a_message_plays_it_while_the_live_player_is_stopped(
    app: AppHarness, touched: str
) -> None:
    """Reddening value: the message stops before it is heard, or its waveform jumps back to the start."""
    _live_conversation(app)
    page = app.page
    wav = _make_wav(20.0)
    held: list[Route] = []
    loading = True

    def serve(route: Route) -> None:
        if loading:
            held.append(route)
        else:
            _serve_ranged(route, wav)

    page.route("**/api/sessions/test-session/turns/971/audio", serve)
    page.evaluate("() => document.getElementById('bot-audio').pause()")
    reply: dict[str, object] = {
        "type": "transcript", "role": "assistant", "id": 971, "session_id": "test-session",
        "text": "An earlier reply.", "language": "en",
    }
    app.receive(reply)
    app.receive({**reply, "type": "transcript_audio", "has_audio": True, "audio_duration_ms": 20_000})
    bubble = _bubble_turn(page, 971)
    _wait_layout_settled(page)

    if touched == "waveform":
        _tap_wave(page, bubble.locator(".wave-bars"), 0.60)
    else:
        bubble.locator(".play-button").click()
    if touched == "play-then-elsewhere":
        page.mouse.click(5, 300)
    page.wait_for_timeout(300)
    if touched == "waveform":
        assert int(bubble.locator(".wave-bars").get_attribute("aria-valuenow") or "0") >= 50

    assert held, "the message was never asked for"
    loading = False
    for route in held:
        # A message that was stopped has given its request up.
        with suppress(PlaywrightError):
            _serve_ranged(route, wav)
    page.wait_for_function(
        "from => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > from; }",
        arg=11 if touched == "waveform" else 0.1, timeout=8_000,
    )
    assert _audio_state(page)["paused"] is False
